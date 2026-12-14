"""Zero-shot LM-based detectors: Binoculars (Hans et al., 2024) and Fast-DetectGPT (Bao et al., 2024).

One forward pass of each model (observer = base LM, performer = instruct LM, same tokenizer) per text;
all criteria are computed from the same logits:

  Binoculars (official repo logic, github.com/ahans30/Binoculars):
    ppl   = mean_t CE(performer_logits_t, x_{t+1})                       (log-perplexity)
    x_ppl = mean_t sum_v softmax(observer_t)_v * -log_softmax(performer_t)_v   (cross-perplexity)
    B = ppl / x_ppl ; lower = more AI  ->  score = -B
  Fast-DetectGPT analytic criterion (github.com/baoguangsheng/fast-detect-gpt):
    ll = sum_t log q(x_t);  mu = sum_t E_{p_ref}[log q];  var = sum_t Var_{p_ref}[log q]
    D = (ll - mu) / sqrt(var) ; higher = more AI
    variants: ref=score=base ("fastdetectgpt_<m>"), ref=instruct/score=base ("..._instref").

Usage: python -I scripts/detectors/zeroshot_lm.py --base Qwen/Qwen2.5-0.5B --inst Qwen/Qwen2.5-0.5B-Instruct \
           --tag qwen2.5-0.5b [--dtype float16] [--limit N] [--check]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MAX_TOKENS, PREDS, load_rows, pick_device, write_items  # noqa: E402

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def criteria(obs_logits, perf_logits, labels, chunk=64):
    """obs_logits, perf_logits: [T, V] predicting labels [T]. Processed in token chunks (float32 per chunk)
    so peak memory stays ~chunk*V floats instead of T*V (needed for the 5 GB cap)."""
    acc = {k: [] for k in ("nll_perf", "xent", "nll_obs", "b_ll", "b_mu", "b_var", "i_mu", "i_var", "p_ll", "p_mu", "p_var")}
    for s in range(0, labels.shape[0], chunk):
        lo = obs_logits[s:s + chunk].float()
        lpf = perf_logits[s:s + chunk].float()
        y = labels[s:s + chunk, None]
        lp_obs = F.log_softmax(lo, -1)
        lp_perf = F.log_softmax(lpf, -1)
        del lo, lpf
        p_obs = lp_obs.exp()
        p_perf = lp_perf.exp()
        ll_obs = lp_obs.gather(-1, y).squeeze(-1)
        ll_perf = lp_perf.gather(-1, y).squeeze(-1)
        acc["nll_perf"].append(-ll_perf)
        acc["xent"].append(-(p_obs * lp_perf).sum(-1))
        acc["nll_obs"].append(-ll_obs)
        for pre, p_ref, lq, ll in (("b", p_obs, lp_obs, ll_obs), ("i", p_perf, lp_obs, ll_obs), ("p", p_perf, lp_perf, ll_perf)):
            mu = (p_ref * lq).sum(-1)
            acc[pre + "_mu"].append(mu)
            acc[pre + "_var"].append((p_ref * lq.square()).sum(-1) - mu.square())
            if pre != "i":
                acc[pre + "_ll"].append(ll)
        del lp_obs, lp_perf, p_obs, p_perf
    c = {k: torch.cat(v) for k, v in acc.items() if v}
    ppl = c["nll_perf"].mean()
    x_ppl = c["xent"].mean()

    def fdg(ll, mu, var):
        return ((ll.sum() - mu.sum()) / var.sum().clamp_min(1e-12).sqrt()).item()

    return {
        "binoculars": (ppl / x_ppl).item(),
        "ppl_perf": ppl.item(),
        "x_ppl": x_ppl.item(),
        "logppl_base": c["nll_obs"].mean().item(),
        "fdg_base": fdg(c["b_ll"], c["b_mu"], c["b_var"]),      # sampling = scoring = base
        "fdg_instref": fdg(c["b_ll"], c["i_mu"], c["i_var"]),   # sampling = instruct, scoring = base
        "fdg_inst": fdg(c["p_ll"], c["p_mu"], c["p_var"]),      # sampling = scoring = instruct
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--inst", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--observer-device", default=None, help="Use cpu to reduce CUDA memory")
    ap.add_argument("--max-len", type=int, default=MAX_TOKENS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check", action="store_true", help="compare dtype vs float32-CPU on a few texts")
    args = ap.parse_args()

    dev = args.device or pick_device()
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.base)
    tok2 = AutoTokenizer.from_pretrained(args.inst)
    assert tok.get_vocab() == tok2.get_vocab(), "observer/performer tokenizers differ"

    def load(name, dt, d):
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt).to(d).eval()
        return m

    observer_dev = args.observer_device or dev
    obs = load(args.base, torch.float32 if observer_dev == "cpu" and dev != "cpu" else dtype, observer_dev)
    perf = load(args.inst, dtype, dev)

    rows = load_rows()
    if args.limit:
        rows = rows[: args.limit]

    @torch.no_grad()
    def score(text, mo, mp, d):
        enc = tok(text, return_tensors="pt", truncation=True, max_length=args.max_len)
        ids = enc["input_ids"].to(d)
        lo = mo(input_ids=ids.to(observer_dev), use_cache=False).logits[0, :-1].to(device=d, dtype=dtype)
        lpf = mp(input_ids=ids, use_cache=False).logits[0, :-1]
        return criteria(lo, lpf, ids[0, 1:]), ids.shape[1]

    if args.check:  # print criteria for a few texts under this dtype/device (run twice to compare)
        for r in rows[:4] + rows[-2:]:
            a, n = score(r["text"], obs, perf, dev)
            print(r["id"], n, {k: round(v, 4) for k, v in a.items()}, flush=True)
        return

    t0 = time.time()
    out, ntok = [], []
    for i, r in enumerate(rows):
        c, n = score(r["text"], obs, perf, dev)
        if not all(math.isfinite(v) for v in c.values()):
            raise ValueError(f"Non-finite scores for {r['id']}: {c}")
        out.append({"id": r["id"], **c})
        ntok.append(n)
        if dev == "mps" and i % 10 == 0:
            torch.mps.empty_cache()
        if i % 100 == 0:
            print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
            if dev == "mps":
                torch.mps.empty_cache()
    dt = time.time() - t0

    PREDS.mkdir(parents=True, exist_ok=True)
    raw = PREDS.parent / "raw" / f"zeroshot_{args.tag}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    with open(raw, "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    write_items(f"binoculars_{args.tag}", [{"id": o["id"], "score": -o["binoculars"]} for o in out])
    write_items(f"fastdetectgpt_{args.tag}", [{"id": o["id"], "score": o["fdg_base"]} for o in out])
    write_items(f"fastdetectgpt_{args.tag}_instref", [{"id": o["id"], "score": o["fdg_instref"]} for o in out])
    write_items(f"logppl_{args.tag}", [{"id": o["id"], "score": -o["logppl_base"]} for o in out])
    meta = {"base": args.base, "inst": args.inst, "dtype": args.dtype, "device": dev,
            "observer_device": observer_dev, "max_len": args.max_len, "n": len(out),
            "runtime_s": round(dt, 1), "mean_tokens": sum(ntok) / len(ntok),
            "frac_truncated": sum(n >= args.max_len for n in ntok) / len(ntok)}
    (PREDS.parent / "raw" / f"zeroshot_{args.tag}.meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main()
