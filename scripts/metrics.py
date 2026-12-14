"""Shared detection metrics (block A of the plan). Every detector uses this module.

A detector produces a predictions file: JSONL with {"id", "score"} where score = P(AI) or any
monotone "AI-ness" score (higher = more AI). Optionally "prob" if calibrated in [0,1].

    python scripts/metrics.py results/preds/<detector>.jsonl [--threshold-from val]

Decision threshold: chosen on the VAL split to maximise macro-F1 (or 0.5 for calibrated probs if
no val preds), then applied unchanged to TEST and to human_extra.

Reports (on test): AUROC, macro-F1, precision/recall/F1 for class AI, TPR@1%FPR, TPR@5%FPR,
FPR on human texts by domain (test humans + human_extra), ECE (if probs), 95% bootstrap CIs
(1000 resamples, grouped by pair_id), and slices domain x mode x length bucket.
Writes results/metrics/<detector>.json
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
DET = Path(os.environ.get("DETECTION_DIR", ROOT / "data/final/detection"))
OUT = Path(os.environ.get("DETECTION_RESULTS", ROOT / "results")) / "metrics"
LEN_BUCKETS = [(0, 200), (200, 300), (300, 600)]
N_BOOT = 1000


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def gold():
    rows = {}
    for s in ["train", "val", "test", "human_extra"]:
        p = DET / f"{s}.jsonl"
        if p.exists():
            for r in load(p):
                rows[r["id"]] = r
    return rows


def tpr_at_fpr(y, s, fpr_target):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def ece(y, p, n_bins=10):
    p = np.asarray(p, float)
    y = np.asarray(y)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def best_threshold(y, s):
    cands = np.unique(s)
    if len(cands) > 400:
        cands = np.quantile(s, np.linspace(0, 1, 401))
    best, bt = -1, 0.5
    for t in cands:
        f = f1_score(y, (s >= t).astype(int), average="macro")
        if f > best:
            best, bt = f, float(t)
    return bt


def core(y, s, t, probs=None):
    y = np.asarray(y)
    s = np.asarray(s, float)
    pred = (s >= t).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
    out = {
        "n": int(len(y)), "n_ai": int(y.sum()),
        "auroc": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None,
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "precision_ai": float(p[0]), "recall_ai": float(r[0]), "f1_ai": float(f[0]),
        "tpr@1fpr": tpr_at_fpr(y, s, 0.01) if 0 < y.sum() < len(y) else None,
        "tpr@5fpr": tpr_at_fpr(y, s, 0.05) if 0 < y.sum() < len(y) else None,
        "fpr": float(pred[y == 0].mean()) if (y == 0).any() else None,
    }
    if probs is not None:
        out["ece"] = ece(y, probs)
    return out


def bootstrap(rows, s_by_id, t, seed=0):
    by_pair = defaultdict(list)
    for r in rows:
        by_pair[r["pair_id"]].append(r)
    pairs = list(by_pair)
    rng = np.random.default_rng(seed)
    acc = defaultdict(list)
    for _ in range(N_BOOT):
        sample = [r for p in rng.choice(pairs, len(pairs)) for r in by_pair[p]]
        y = np.array([r["label"] == "ai" for r in sample], int)
        if not 0 < y.sum() < len(y):
            continue
        s = np.array([s_by_id[r["id"]] for r in sample])
        m = core(y, s, t)
        for k in ["auroc", "macro_f1", "tpr@1fpr", "tpr@5fpr"]:
            acc[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in acc.items()}


def length_bucket(n):
    for lo, hi in LEN_BUCKETS:
        if lo <= n < hi:
            return f"{lo}-{hi}"
    return f"{LEN_BUCKETS[-1][1]}+"


def evaluate(pred_path, name=None):
    preds = {r["id"]: r for r in load(pred_path)}
    name = name or Path(pred_path).stem
    G = gold()
    s_by_id = {i: float(p["score"]) for i, p in preds.items()}
    has_prob = all("prob" in p for p in preds.values())

    val = [G[i] for i in preds if i in G and G[i]["split"] == "val"]
    if val:
        t = best_threshold(np.array([r["label"] == "ai" for r in val], int),
                           np.array([s_by_id[r["id"]] for r in val]))
        t_src = "val_macro_f1"
    else:
        t, t_src = 0.5, "fixed_0.5"

    test = [G[i] for i in preds if i in G and G[i]["split"] == "test"]
    y = np.array([r["label"] == "ai" for r in test], int)
    s = np.array([s_by_id[r["id"]] for r in test])
    probs = [float(preds[r["id"]]["prob"]) for r in test] if has_prob else None
    res = {"detector": name, "threshold": t, "threshold_source": t_src,
           "test": core(y, s, t, probs), "ci95": bootstrap(test, s_by_id, t)}

    # FPR on human texts by domain: test humans + human_extra (if scored)
    hum = [G[i] for i in preds if i in G and G[i]["label"] == "human" and G[i]["split"] in ("test", "human_extra")]
    fpr_dom = defaultdict(list)
    for r in hum:
        fpr_dom[r["domain"]].append(s_by_id[r["id"]] >= t)
    res["fpr_human_by_domain"] = {d: {"n": len(v), "fpr": float(np.mean(v))} for d, v in sorted(fpr_dom.items())}

    # slices on test: AI of a given slice vs ALL test humans of the same domain
    slices = {}
    for d in sorted({r["domain"] for r in test}):
        hd = [r for r in test if r["domain"] == d and r["label"] == "human"]
        for mode in ["zero_shot", "few_shot"]:
            ad = [r for r in test if r["domain"] == d and r["mode"] == mode]
            rs = hd + ad
            yy = np.array([r["label"] == "ai" for r in rs], int)
            ss = np.array([s_by_id[r["id"]] for r in rs])
            slices[f"{d}|{mode}"] = core(yy, ss, t)
    for mode in ["zero_shot", "few_shot"]:
        rs = [r for r in test if r["mode"] in ("human", mode)]
        yy = np.array([r["label"] == "ai" for r in rs], int)
        slices[f"ALL|{mode}"] = core(yy, np.array([s_by_id[r["id"]] for r in rs]), t)
    for b in sorted({length_bucket(r["n_words"]) for r in test}):
        rs = [r for r in test if length_bucket(r["n_words"]) == b]
        yy = np.array([r["label"] == "ai" for r in rs], int)
        if 0 < yy.sum() < len(yy):
            slices[f"len|{b}"] = core(yy, np.array([s_by_id[r["id"]] for r in rs]), t)
    res["slices"] = slices

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    m = res["test"]
    ci = res["ci95"]
    print(f"{name}: AUROC={m['auroc']:.3f} {ci.get('auroc')}  macroF1={m['macro_f1']:.3f}  "
          f"P_ai={m['precision_ai']:.3f} R_ai={m['recall_ai']:.3f}  TPR@1%={m['tpr@1fpr']:.3f} "
          f"TPR@5%={m['tpr@5fpr']:.3f}" + (f"  ECE={m['ece']:.3f}" if 'ece' in m else ""))
    return res


if __name__ == "__main__":
    for p in sys.argv[1:]:
        evaluate(p)
