"""Fine-tune a transformer encoder as a binary AI-text detector (human=0, ai=1).

    python -m scripts.detectors.finetune_classifier --model FacebookAI/xlm-roberta-base --name xlmr_base

- trains on data/final/detection/train.jsonl (optionally restricted to some domains, for LODO probes)
- class imbalance (240 human / 480 AI) handled with inverse-frequency class weights in the CE loss
- selects the epoch on VAL (AUROC, tie-break: lower val loss); keeps best weights in RAM
- after training: scores val / test / human_extra ONCE with the best weights ->
  results/preds/<name>.jsonl  ({"id","score","prob"}, prob = softmax P(AI))
- training curve + wall-clock -> results/analysis/<name>_training.json
- best checkpoint -> models/<name>/ (unless --no-save)
Texts are never printed.
"""
import argparse
import json
import math
import os
import sys
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
DET = Path(os.environ.get("DETECTION_DIR", ROOT / "data/final/detection"))
RESULTS = Path(os.environ.get("DETECTION_RESULTS", ROOT / "results"))


def load(p):
    if not Path(p).exists():  # e.g. no human_extra in an extra scoring set
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def batches(rows, tok, bs, max_len, shuffle, rng=None):
    idx = list(range(len(rows)))
    if shuffle:
        rng.shuffle(idx)
    else:  # sort by length for efficient inference
        idx.sort(key=lambda i: rows[i]["n_words"])
    for i in range(0, len(idx), bs):
        chunk = [rows[j] for j in idx[i:i + bs]]
        enc = tok([r["text"] for r in chunk], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        y = torch.tensor([int(r["label"] == "ai") for r in chunk])
        yield chunk, enc, y


@torch.no_grad()
def predict(model, rows, tok, bs, max_len, dev, weight=None, precision=None):
    model.eval()
    out, losses = {}, []
    lossf = torch.nn.CrossEntropyLoss(weight=weight, reduction="sum")
    for chunk, enc, y in batches(rows, tok, bs, max_len, shuffle=False):
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.autocast(dev.type, dtype=precision, enabled=precision is not None):
            logits = model(**enc).logits.float()
        losses.append(lossf(logits, y.to(dev)).item())
        lp = torch.log_softmax(logits, -1).cpu()
        for r, l in zip(chunk, lp):
            out[r["id"]] = {"score": float(l[1] - l[0]), "prob": float(l[1].exp())}
        del enc, logits
        if dev.type == "mps":
            torch.mps.empty_cache()
    return out, sum(losses) / len(rows)


def val_metrics(rows, preds):
    y = np.array([r["label"] == "ai" for r in rows], int)
    s = np.array([preds[r["id"]]["score"] for r in rows])
    p = np.array([preds[r["id"]]["prob"] for r in rows])
    return {"auroc": float(roc_auc_score(y, s)),
            "macro_f1@0.5": float(f1_score(y, (p >= 0.5).astype(int), average="macro"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_domains", default=None, help="comma list; default all")
    ap.add_argument("--test_domain", default=None, help="LODO: only score test rows of this domain")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--train_emb", action="store_true", help="also train word embeddings (default: frozen to save RAM)")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (less activation memory)")
    ap.add_argument("--device", default=None, help="force cuda/mps/cpu (cpu = predictable memory under a hard cap)")
    ap.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    ap.add_argument("--infer_from", default=None, help="internal: skip training, score with the checkpoint in this dir")
    a = ap.parse_args()

    set_seed(a.seed)
    dev = torch.device(a.device) if a.device else torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if dev.type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable in this PyTorch installation")
    if a.precision != "fp32" and dev.type != "cuda":
        ap.error("Mixed precision in this trainer requires CUDA")
    if a.precision == "bf16" and not torch.cuda.is_bf16_supported():
        ap.error("Use fp16 or fp32 on a GPU without bf16 support")
    precision = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[a.precision]
    train = load(DET / "train.jsonl")
    val = load(DET / "val.jsonl")
    test = load(DET / "test.jsonl")
    extra = [] if os.environ.get("DETECTION_SKIP_EXTRA") == "1" else load(DET / "human_extra.jsonl")
    if a.train_domains:
        doms = set(a.train_domains.split(","))
        train = [r for r in train if r["domain"] in doms]
        val = [r for r in val if r["domain"] in doms]  # model selection on seen domains only
    if a.test_domain:
        test = [r for r in test if r["domain"] == a.test_domain]
        extra = [r for r in extra if r["domain"] == a.test_domain]
    # val preds written = val used for selection (seen domains only in LODO) -> threshold from seen domains
    val_out = val

    if a.infer_from:  # scoring only: no class weights / model init needed
        return infer(a, dev, val_out, test, extra, precision)
    n_ai = sum(r["label"] == "ai" for r in train)
    n_h = len(train) - n_ai
    if not n_ai or not n_h or len({r["label"] for r in val}) != 2 or not test:
        ap.error("Train and validation need both classes and the test split cannot be empty")
    cw = torch.tensor([len(train) / (2 * n_h), len(train) / (2 * n_ai)], dtype=torch.float32)
    print(f"[{a.name}] device={dev} train={len(train)} (human={n_h}, ai={n_ai}) class_w={cw.tolist()}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model, use_fast=a.model != "microsoft/mdeberta-v3-base")
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(dev)
    if not a.train_emb:  # 250K-vocab embeddings = ~70% of XLM-R params; freezing saves ~3 GB of grads+Adam state
        model.get_input_embeddings().weight.requires_grad_(False)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[{a.name}] trainable params {n_tr/1e6:.1f}M / {n_all/1e6:.1f}M", flush=True)
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight", "LayerNorm.bias"]
    params = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)], "weight_decay": a.wd},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=a.lr, foreach=False)  # foreach=True keeps temp copies of all params (5 GB cap)
    steps_per_epoch = math.ceil(len(train) / a.bs / a.accum)
    total = steps_per_epoch * a.epochs
    sch = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
    # sum / batch size, not reduction="mean": mean divides by the batch weights, so with bs=1 class weights cancel out
    lossf = torch.nn.CrossEntropyLoss(weight=cw.to(dev), reduction="sum")
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16)
    rng = random.Random(a.seed)

    log = {"name": a.name, "model": a.model, "args": vars(a), "device": str(dev), "class_weights": cw.tolist(),
           "n_train": len(train), "trainable_params": n_tr, "epochs": []}
    best, best_key, best_state = None, None, None
    ckpt = ROOT / "models" / f"{a.name}_best_trainable.pt"
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        te = time.time()
        tr_loss, nb = 0.0, 0
        opt.zero_grad()
        for step, (_, enc, y) in enumerate(batches(train, tok, a.bs, a.max_len, True, rng), 1):
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.autocast(dev.type, dtype=precision, enabled=precision is not None):
                logits = model(**enc).logits.float()
                loss = lossf(logits, y.to(dev)) / len(y)
            scaler.scale(loss / a.accum).backward()
            tr_loss += loss.item()
            nb += 1
            if step % a.accum == 0 or step * a.bs >= len(train):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                previous_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    sch.step()
                opt.zero_grad()
                if dev.type == "mps":
                    torch.mps.empty_cache()
            if step % 20 == 0:
                print(f"  ep{ep} step{step} loss={tr_loss / nb:.4f} {time.time() - te:.0f}s", flush=True)
        train_time = time.time() - te
        opt.zero_grad(set_to_none=True)
        if dev.type == "mps":
            torch.mps.empty_cache()
        vp, vloss = predict(model, val, tok, a.bs, a.max_len, dev, cw.to(dev), precision)
        vm = val_metrics(val, vp)
        rec = {"epoch": ep, "train_loss": tr_loss / nb, "val_loss": vloss, **{f"val_{k}": v for k, v in vm.items()},
               "epoch_train_sec": round(train_time, 1), "epoch_total_sec": round(time.time() - te, 1)}
        log["epochs"].append(rec)
        print(f"[{a.name}] {json.dumps(rec)}", flush=True)
        key = (vm["auroc"], -vloss)
        if best_key is None or key > best_key:
            best_key, best = key, ep
            best_state = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, ckpt)  # trainable weights only (~350 MB); survives a kill at the end
            del best_state
            best_state = None
        if dev.type == "mps":
            torch.mps.empty_cache()
    log["train_wall_sec"] = round(time.time() - t0, 1)
    log["best_epoch"] = best
    if dev.type == "cuda":
        log["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(dev)
        log["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(dev)
    # Final scoring runs in a FRESH process (os.execv): on MPS the training process never gives memory back
    # to the OS, and save_pretrained() makes a full extra copy -> both pushed the footprint over the 5 GB cap.
    # The best trainable weights are already on disk (ckpt); the fresh process = base model + these weights.
    analysis = RESULTS / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    (analysis / f"{a.name}_training.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"[{a.name}] best_epoch={best} train_wall={log['train_wall_sec']}s -> {ckpt}; scoring in fresh process", flush=True)
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, "-m", "scripts.detectors.finetune_classifier", *sys.argv[1:], "--infer_from", str(ckpt)])


def load_checkpoint(model_id, checkpoint, dev, *, require_all=False):
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=model_id != "microsoft/mdeberta-v3-base")
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2)
    missing, unexpected = model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=False,
    )
    required = {name for name, _ in model.named_parameters() if require_all or "classifier" in name}
    missing_required = required.intersection(missing)
    if unexpected or missing_required:
        raise ValueError(f"Incompatible checkpoint {checkpoint}: missing={sorted(missing_required)}, unexpected={unexpected}")
    return model.to(dev).eval(), tok


def infer(a, dev, val_out, test, extra, precision):
    d = Path(a.infer_from)
    model, tok = load_checkpoint(a.model, d, dev, require_all=a.train_emb)
    ti = time.time()
    preds = {}
    for rows in (val_out, test, extra):
        if not rows:
            continue
        p, _ = predict(model, rows, tok, a.bs, a.max_len, dev, precision=precision)
        preds.update(p)
        if dev.type == "mps":
            torch.mps.empty_cache()
    out = RESULTS / "preds" / f"{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for i, p in preds.items():
            f.write(json.dumps({"id": i, **p}) + "\n")
    lp = RESULTS / "analysis" / f"{a.name}_training.json"
    lp.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(lp.read_text()) if lp.exists() else {}
    log["inference_sec"] = round(time.time() - ti, 1)
    lp.write_text(json.dumps(log, indent=1), encoding="utf-8")
    if a.no_save:
        d.unlink(missing_ok=True)
    print(f"[{a.name}] preds={len(preds)} -> {out}", flush=True)

if __name__ == "__main__":
    main()
