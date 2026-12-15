"""Statistical robustness checks on existing predictions (no model inference, CPU only).

S1. H2: paired bootstrap of dAUROC = AUROC(human vs few-shot) - AUROC(human vs zero-shot) on test.
    Resampling unit = pair_id (human + its zs + its fs move together), stratified by domain.
    95% percentile CI, two-sided bootstrap p, Holm correction across detectors.
S2. E2 (MamayLM): bootstrap CIs for AUROC vs Claude, vs MamayLM and their difference.
    Trainable baselines are retrained exactly as in eval_cross_generator.py; fixed detectors use preds.
    Resampling unit = pair_id (human + Claude zs/fs + MamayLM zs/fs of the same target).
S3. TPR at 1% / 5% FPR with the threshold set on a large human pool (test humans + human_extra, 1243)
    instead of 80 test humans, where "1% FPR" means "0 false positives".
S4. Score direction: AUROC on val (overall and per domain) -> sign chosen on val -> test AUROC.
S5. Sensitivity: test AUROC without the AI texts flagged possibly_edited (scripts/data/add_edit_flags.py).

Writes results/analysis/robustness_stats.json and results/robustness_tables.md
Usage: python -m scripts.evaluation.robustness_stats [--tables-only]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.detectors.stylo_features import featurize
from scripts.evaluation import eval_cross_generator as ecg

ROOT = Path(__file__).resolve().parents[2]

DET = ROOT / "data" / "final" / "detection"
P = ROOT / "results" / "preds"
N_BOOT = 2000
DOMS = ["news", "fiction", "wikipedia", "court"]
NAMES = {
    "tfidf_char_lr": "TF-IDF char 2–5 + LogReg",
    "llmjudge_sonnet": "LLM-judge Sonnet*",
    "stylo_lgbm": "Стилометрія + LightGBM",
    "xlmr_base": "XLM-R-base (fine-tune)",
    "ukr_roberta_base": "ukr-roberta-base (1 епоха)",
    "llmjudge_haiku": "LLM-judge Haiku",
    "hf_bibbbu_xlmr": "HF bibbbu multilingual",
    "binoculars_qwen2.5-0.5b": "Binoculars (Qwen2.5-0.5B)",
    "fastdetectgpt_qwen2.5-0.5b": "Fast-DetectGPT (Qwen2.5-0.5B)",
    "fastdetectgpt_qwen2.5-0.5b_instref": "Fast-DetectGPT, instruct-референс",
    "hf_chatgpt_roberta_en": "HF ChatGPT detector (EN)",
    "logppl_qwen2.5-0.5b": "Log-perplexity (Qwen2.5-0.5B)",
}
LLM_JUDGES = {"llmjudge_sonnet", "llmjudge_haiku"}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def scores(name):
    return {r["id"]: float(r["score"]) for r in load(P / f"{name}.jsonl")}


def auc(h, a):
    if len(h) == 0 or len(a) == 0:
        return np.nan
    return float(roc_auc_score(np.r_[np.zeros(len(h)), np.ones(len(a))], np.r_[h, a]))


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def boot_p(deltas):
    d = np.asarray(deltas, float)
    d = d[~np.isnan(d)]
    return float(min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean())))


def holm(ps):
    keys = sorted(ps, key=ps.get)
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def stratified_pairs(groups_by_dom, rng):
    """Resample pair_ids with replacement within each domain."""
    out = []
    for pids in groups_by_dom.values():
        out.extend(rng.choice(pids, len(pids)))
    return out


# ---------------------------------------------------------------- S1
def s1_h2(test):
    by_pair = defaultdict(dict)
    for r in test:
        by_pair[r["pair_id"]][r["mode"]] = r["id"]
    pairs = [p for p, d in by_pair.items() if {"human", "zero_shot", "few_shot"} <= set(d)]
    dom_of = {r["pair_id"]: r["domain"] for r in test}
    by_dom = defaultdict(list)
    for p in pairs:
        by_dom[dom_of[p]].append(p)
    out = {}
    for det in NAMES:
        sc = scores(det)
        H = {p: sc[by_pair[p]["human"]] for p in pairs}
        Z = {p: sc[by_pair[p]["zero_shot"]] for p in pairs}
        F = {p: sc[by_pair[p]["few_shot"]] for p in pairs}

        def stat(ps):
            h = [H[p] for p in ps]
            z, f = auc(h, [Z[p] for p in ps]), auc(h, [F[p] for p in ps])
            return z, f, f - z
        z0, f0, d0 = stat(pairs)
        rng = np.random.default_rng(0)
        bs = np.array([stat(stratified_pairs(by_dom, rng)) for _ in range(N_BOOT)])
        per_dom = {}
        for d, ps in by_dom.items():
            zd, fd, dd = stat(ps)
            rng_d = np.random.default_rng(1)
            bd = [stat(list(rng_d.choice(ps, len(ps))))[2] for _ in range(N_BOOT)]
            per_dom[d] = {"auroc_zs": zd, "auroc_fs": fd, "delta": dd, "delta_ci95": ci(bd), "p": boot_p(bd)}
        out[det] = {"n_pairs": len(pairs), "auroc_zs": z0, "auroc_fs": f0, "delta": d0,
                    "auroc_zs_ci95": ci(bs[:, 0]), "auroc_fs_ci95": ci(bs[:, 1]),
                    "delta_ci95": ci(bs[:, 2]), "p": boot_p(bs[:, 2]), "by_domain": per_dom}
    adj = holm({k: v["p"] for k, v in out.items()})
    for k in out:
        out[k]["p_holm"] = adj[k]
        out[k]["significant"] = bool(out[k]["delta_ci95"][1] < 0 or out[k]["delta_ci95"][0] > 0)
        out[k]["significant_holm"] = bool(adj[k] < 0.05)
    return out


# ---------------------------------------------------------------- S2
def s2_mamay():
    trH, trC, trM = ecg.part("train")
    teH, teC, teM = ecg.part("test")
    test_rows = teH + teC + teM
    sc_sets = {}
    feats = {r["id"]: featurize(r["text"]) for r in trH + trC + trM + test_rows}
    train_sets = {"Claude": trH + trC, "MamayLM": trH + trM, "Claude+MamayLM": trH + trC + trM}
    for tname, rows in train_sets.items():
        sc_sets[f"TF-IDF, train {tname}"] = ecg.tfidf_scores(rows, test_rows)
        sc_sets[f"Стилометрія, train {tname}"] = ecg.stylo_scores(rows, test_rows, feats)
    fixed = {"XLM-R-base (fine-tune на Claude)": ("xlmr_base", "xlmr_base_mamay"),
             "ukr-roberta-base (1 епоха, на Claude)": ("ukr_roberta_base", "ukr_roberta_base_mamay"),
             "HF bibbbu multilingual": ("hf_bibbbu_xlmr", "hf_bibbbu_xlmr_mamay"),
             "Binoculars (Qwen2.5-0.5B)": ("binoculars_qwen2.5-0.5b", "binoculars_qwen2.5-0.5b_mamay"),
             "Fast-DetectGPT (Qwen2.5-0.5B)": ("fastdetectgpt_qwen2.5-0.5b", "fastdetectgpt_qwen2.5-0.5b_mamay")}
    for name, (b, m) in fixed.items():
        s = scores(b)
        s.update(scores(m))
        if any(r["id"] not in s for r in test_rows):
            print(f"S2 skip ({m} has no preds for part of the current MamayLM split):", name)
            continue
        sc_sets[name] = s

    grp = defaultdict(lambda: {"h": [], "c": [], "m": []})
    for k, rows in (("h", teH), ("c", teC), ("m", teM)):
        for r in rows:
            grp[r["pair_id"]][k].append(r["id"])
    dom_of = {r["pair_id"]: r["domain"] for r in test_rows}
    by_dom = defaultdict(list)
    for p in grp:
        by_dom[dom_of[p]].append(p)
    pairs = list(grp)

    out = {"n_test": {"human": len(teH), "claude": len(teC), "mamay": len(teM), "pairs": len(pairs)}, "detectors": {}}
    for name, sc in sc_sets.items():
        def stat(ps):
            h = [sc[i] for p in ps for i in grp[p]["h"]]
            c = auc(h, [sc[i] for p in ps for i in grp[p]["c"]])
            m = auc(h, [sc[i] for p in ps for i in grp[p]["m"]])
            return c, m, m - c
        c0, m0, d0 = stat(pairs)
        rng = np.random.default_rng(0)
        bs = np.array([stat(stratified_pairs(by_dom, rng)) for _ in range(N_BOOT)])
        out["detectors"][name] = {"vs_claude": c0, "vs_claude_ci95": ci(bs[:, 0]),
                                  "vs_mamay": m0, "vs_mamay_ci95": ci(bs[:, 1]),
                                  "delta_mamay_minus_claude": d0, "delta_ci95": ci(bs[:, 2]), "p": boot_p(bs[:, 2])}
    return out


# ---------------------------------------------------------------- S3
def s3_tpr_pool(G):
    test = [r for r in G.values() if r["split"] == "test"]
    pool = [r for r in G.values() if r["label"] == "human" and r["split"] in ("test", "human_extra")]
    ai = [r for r in test if r["label"] == "ai"]
    out = {}
    for det in NAMES:
        old = json.loads((ROOT / "results" / "metrics" / f"{det}.json").read_text())["test"]
        res = {"tpr@1fpr_test80": old["tpr@1fpr"], "tpr@5fpr_test80": old["tpr@5fpr"]}
        if det in LLM_JUDGES:
            res["note"] = "LLM-judge scored only the 240 test texts; no large human pool"
            out[det] = res
            continue
        sc = scores(det)
        h = np.array([sc[r["id"]] for r in pool])
        a = np.array([sc[r["id"]] for r in ai])
        res["n_human_pool"] = int(len(h))
        rng = np.random.default_rng(0)
        for q in (0.01, 0.05):
            t = float(np.quantile(h, 1 - q, method="higher"))
            tpr = float((a > t).mean())
            fpr = float((h > t).mean())
            bt = []
            for _ in range(N_BOOT):
                hb = rng.choice(h, len(h))
                ab = rng.choice(a, len(a))
                tb = np.quantile(hb, 1 - q, method="higher")
                bt.append((ab > tb).mean())
            k = int(q * 100)
            res[f"thr@{k}fpr"] = t
            res[f"realised_fpr@{k}"] = fpr
            res[f"tpr@{k}fpr_pool"] = tpr
            res[f"tpr@{k}fpr_pool_ci95"] = ci(bt)
            res[f"tpr@{k}fpr_pool_zs"] = float(np.mean([sc[r["id"]] > t for r in ai if r["mode"] == "zero_shot"]))
            res[f"tpr@{k}fpr_pool_fs"] = float(np.mean([sc[r["id"]] > t for r in ai if r["mode"] == "few_shot"]))
        # FPR at 1% threshold by human domain (pool is court/wiki-heavy)
        t1 = res["thr@1fpr"]
        res["fpr_by_domain_at_1pct_thr"] = {d: float(np.mean([sc[r["id"]] > t1 for r in pool if r["domain"] == d]))
                                            for d in DOMS}
        out[det] = res
    return out


# ---------------------------------------------------------------- S4
def s4_direction(G):
    out = {}
    for det in NAMES:
        if det in LLM_JUDGES:
            continue
        sc = scores(det)
        res = {}
        for split in ("val", "test"):
            rows = [r for r in G.values() if r["split"] == split and r["id"] in sc]
            for d in ["ALL"] + DOMS:
                rr = [r for r in rows if d == "ALL" or r["domain"] == d]
                res.setdefault(d, {})[split] = auc([sc[r["id"]] for r in rr if r["label"] == "human"],
                                                   [sc[r["id"]] for r in rr if r["label"] == "ai"])
        for d in res:
            sign = 1 if res[d]["val"] >= 0.5 else -1
            res[d]["sign_from_val"] = sign
            res[d]["test_signed"] = res[d]["test"] if sign == 1 else 1 - res[d]["test"]
        out[det] = res
    return out


# ---------------------------------------------------------------- S5
def s5_edited(G):
    test = [r for r in G.values() if r["split"] == "test"]
    keep = [r for r in test if not r.get("possibly_edited")]
    out = {"n_flagged_test": len(test) - len(keep)}
    for det in NAMES:
        sc = scores(det)
        f = lambda rows: auc([sc[r["id"]] for r in rows if r["label"] == "human"],
                             [sc[r["id"]] for r in rows if r["label"] == "ai"])
        out[det] = {"auroc_all": f(test), "auroc_without_flagged": f(keep)}
    return out


# ---------------------------------------------------------------- tables
def fmt(x, d=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def fci(c, d=3):
    return f"[{c[0]:.{d}f}; {c[1]:.{d}f}]"


def tables(R):
    L = ["# Статистична перевірка результатів (`scripts/evaluation/robustness_stats.py`)\n",
         f"Bootstrap: {N_BOOT} вибірок, одиниця = `pair_id`, стратифіковано за доменом.\n",
         "## S1. H2: few-shot проти zero-shot (парний bootstrap, test)\n",
         "Δ = AUROC(люди vs few-shot) − AUROC(люди vs zero-shot). Δ < 0 означає, що few-shot важче детектувати.\n",
         "| Детектор | zero-shot | few-shot | Δ [95% CI] | p | p (Holm) | значущо? |",
         "|---|---|---|---|---|---|---|"]
    for k, v in sorted(R["S1"].items(), key=lambda kv: kv[1]["delta"]):
        sig = "так" if v["significant_holm"] else ("лише без поправки" if v["significant"] else "ні")
        L.append(f"| {NAMES[k]} | {fmt(v['auroc_zs'])} | {fmt(v['auroc_fs'])} | {v['delta']:+.3f} {fci(v['delta_ci95'])} "
                 f"| {v['p']:.3f} | {v['p_holm']:.3f} | {sig} |")
    L += ["\n**Δ за доменом** (20 пар у кожному; * = 95% CI не містить 0)\n",
          "| Детектор | " + " | ".join(DOMS) + " |", "|---|" + "---|" * len(DOMS)]
    for k, v in sorted(R["S1"].items(), key=lambda kv: kv[1]["delta"]):
        cells = []
        for d in DOMS:
            x = v["by_domain"][d]
            star = "*" if x["delta_ci95"][1] < 0 or x["delta_ci95"][0] > 0 else ""
            cells.append(f"{x['delta']:+.2f}{star}")
        L.append(f"| {NAMES[k]} | " + " | ".join(cells) + " |")

    s2 = R["S2"]
    n = s2["n_test"]
    L += [f"\n## S2. MamayLM: AUROC з 95% CI\n",
          f"Тест: {n['human']} людських, {n['claude']} Claude, {n['mamay']} MamayLM ({n['pairs']} пар, 4 домени).\n",
          "| Детектор | → Claude [95% CI] | → MamayLM [95% CI] | Δ (MamayLM − Claude) [95% CI] | p |",
          "|---|---|---|---|---|"]
    for k, v in s2["detectors"].items():
        L.append(f"| {k} | {fmt(v['vs_claude'])} {fci(v['vs_claude_ci95'])} | {fmt(v['vs_mamay'])} {fci(v['vs_mamay_ci95'])} "
                 f"| {v['delta_mamay_minus_claude']:+.3f} {fci(v['delta_ci95'])} | {v['p']:.3f} |")

    L += ["\n## S3. TPR при фіксованому FPR: поріг на 1243 людських текстах (test + human_extra)\n",
          "На 80 людських текстах test «1% FPR» означає нуль хибних спрацювань, тому стара колонка фактично = TPR@0%FPR.\n",
          "| Детектор | TPR@1% (80 людей, старе) | TPR@1% (1243 людей) [95% CI] | zs / fs | TPR@5% (старе) | TPR@5% (1243) [95% CI] |",
          "|---|---|---|---|---|---|"]
    for k, v in R["S3"].items():
        if "note" in v:
            L.append(f"| {NAMES[k]} | {fmt(v['tpr@1fpr_test80'], 2)} | – (лише 80 людей) | – | {fmt(v['tpr@5fpr_test80'], 2)} | – |")
            continue
        L.append(f"| {NAMES[k]} | {fmt(v['tpr@1fpr_test80'], 2)} | {fmt(v['tpr@1fpr_pool'], 2)} {fci(v['tpr@1fpr_pool_ci95'], 2)} "
                 f"| {v['tpr@1fpr_pool_zs']:.2f} / {v['tpr@1fpr_pool_fs']:.2f} | {fmt(v['tpr@5fpr_test80'], 2)} "
                 f"| {fmt(v['tpr@5fpr_pool'], 2)} {fci(v['tpr@5fpr_pool_ci95'], 2)} |")
    L += ["\nFPR за доменом людей при порозі «1% загалом» (пул на 40% із судових рішень):\n",
          "| Детектор | " + " | ".join(DOMS) + " |", "|---|" + "---|" * len(DOMS)]
    for k, v in R["S3"].items():
        if "note" not in v:
            L.append(f"| {NAMES[k]} | " + " | ".join(f"{v['fpr_by_domain_at_1pct_thr'][d]:.3f}" for d in DOMS) + " |")

    L += ["\n## S4. Напрямок оцінки: знак визначено на val\n",
          "Клітинка: AUROC val / AUROC test (сирий); «↻ x» = на val напрямок перевернутий, x = AUROC test "
          "з перевернутим знаком. У домені лише 20 людських текстів на val і 20 на test.\n",
          "| Детектор | ALL | " + " | ".join(DOMS) + " |", "|---|---|" + "---|" * len(DOMS)]
    for k, v in R["S4"].items():
        cells = []
        for d in ["ALL"] + DOMS:
            x = v[d]
            cells.append(f"{x['val']:.2f} / {x['test']:.2f}" + (f" ↻ {x['test_signed']:.2f}" if x["sign_from_val"] < 0 else ""))
        L.append(f"| {NAMES[k]} | " + " | ".join(cells) + " |")

    s5 = R["S5"]
    L += [f"\n## S5. Чутливість до ручних правок ({s5['n_flagged_test']} AI-текстів у test із `possibly_edited`)\n",
          "| Детектор | AUROC усі | AUROC без позначених | Δ |", "|---|---|---|---|"]
    for k in NAMES:
        v = s5[k]
        L.append(f"| {NAMES[k]} | {v['auroc_all']:.3f} | {v['auroc_without_flagged']:.3f} | "
                 f"{v['auroc_without_flagged'] - v['auroc_all']:+.3f} |")
    return "\n".join(L) + "\n"


def main():
    if "--tables-only" in sys.argv:
        R = json.loads((ROOT / "results" / "analysis" / "robustness_stats.json").read_text(encoding="utf-8"))
        (ROOT / "results" / "robustness_tables.md").write_text(tables(R), encoding="utf-8")
        return
    G = {}
    for s in ["train", "val", "test", "human_extra"]:
        for r in load(DET / f"{s}.jsonl"):
            G[r["id"]] = r
    test = [r for r in G.values() if r["split"] == "test"]
    R = {}
    print("S1 ...", flush=True)
    R["S1"] = s1_h2(test)
    print("S2 ...", flush=True)
    R["S2"] = s2_mamay()
    print("S3 ...", flush=True)
    R["S3"] = s3_tpr_pool(G)
    print("S4, S5 ...", flush=True)
    R["S4"] = s4_direction(G)
    R["S5"] = s5_edited(G)
    (ROOT / "results" / "analysis" / "robustness_stats.json").write_text(
        json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    md = tables(R)
    (ROOT / "results" / "robustness_tables.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
