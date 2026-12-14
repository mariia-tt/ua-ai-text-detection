"""Shared helpers for detector scripts: load splits, write prediction files, run metrics.

NOTE: reconstructed after an accidental overwrite; API used by tfidf_char_lr.py
(ANALYSIS, load_all, run_metrics, write_preds(name, frames)) plus helpers used by the
zero-shot / HF detector scripts (load_rows, write_items, pick_device, MAX_TOKENS).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DET = Path(os.environ["DETECTION_DIR"]) if os.environ.get("DETECTION_DIR") else ROOT / "data" / "final" / "detection"
RESULTS = Path(os.environ.get("DETECTION_RESULTS", ROOT / "results"))
PREDS = RESULTS / "preds"
ANALYSIS = RESULTS / "analysis"
SPLITS = ["train", "val", "test", "human_extra"]
SCORE_SPLITS = ["val", "test", "human_extra"]
MAX_TOKENS = 512


def _load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_all():
    """dict split -> DataFrame (all columns + y = 1 if label == 'ai')."""
    import pandas as pd
    out = {}
    for s in SPLITS:
        p = DET / f"{s}.jsonl"
        if p.exists():
            df = pd.DataFrame(_load(p))
            df["y"] = (df["label"] == "ai").astype(int)
            out[s] = df.reset_index(drop=True)
    return out


def load_rows(splits=SCORE_SPLITS):
    rows = []
    for s in splits:
        if s == "human_extra" and os.environ.get("DETECTION_SKIP_EXTRA") == "1":
            continue
        if (DET / f"{s}.jsonl").exists():
            rows += _load(DET / f"{s}.jsonl")
    return rows


def write_preds(name, frames, calib=None):
    """frames: list of (DataFrame with 'id', array of P(AI)). Writes {"id","score","prob"}.
    score = raw P(AI); prob = calib(raw) if a calibrator (e.g. platt_on_val) is given, else raw."""
    PREDS.mkdir(parents=True, exist_ok=True)
    p = PREDS / f"{name}.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for df, probs in frames:
            pc = calib(probs) if calib is not None else probs
            for i, pr, c in zip(df["id"], probs, pc):
                f.write(json.dumps({"id": i, "score": float(pr), "prob": float(c)}) + "\n")
    return p


def write_items(name, items):
    """items: list of dicts with at least id, score (higher = more AI)."""
    PREDS.mkdir(parents=True, exist_ok=True)
    p = PREDS / f"{name}.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return p


def run_metrics(path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import metrics
    return metrics.evaluate(path)


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def platt_on_val(p_val, y_val):
    """Platt scaling fitted on VAL raw probabilities (logit -> LR). Returns callable."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = LogisticRegression(C=1e6).fit(lg(np.asarray(p_val)), y_val)
    return lambda p: m.predict_proba(lg(np.asarray(p)))[:, 1]
