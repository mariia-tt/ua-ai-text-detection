"""TF-IDF + LogReg on the same tests as the GPU encoders, trained on Claude and on Claude + MamayLM.

Same grid and selection rule as scripts/detectors/tfidf_char_lr.py: tuned by AUROC on the val split of its own
training set, fitted on train only. Scores val / test / human_extra, MamayLM, Qwen, and, if the files exist,
Name That LLM (English + Ukrainian translations) and the LPNU theses. CPU only.

    python -m scripts.evaluation.eval_tfidf_generators [--kaggle name-that-llm/train.csv]
    python -m scripts.evaluation.eval_gpu_encoders        # table with TF-IDF next to the encoders

Writes results/gpu/preds/tfidf*.jsonl and results/gpu/tfidf_external.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from scripts.evaluation.metrics import best_threshold, load

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "data" / "final"
OUT = ROOT / "results" / "gpu"
GRID_VEC = [("char_wb", (2, 5)), ("char_wb", (1, 4)), ("char", (2, 5)), ("char_wb", (3, 6))]
GRID_C = [0.1, 0.3, 1, 3, 10, 30, 100]


def fit(train, val):
    y, yv = ([r["label"] == "ai" for r in rows] for rows in (train, val))
    best = None
    for an, ng in GRID_VEC:
        vec = TfidfVectorizer(analyzer=an, ngram_range=ng, sublinear_tf=True, max_features=200_000,
                              min_df=2, lowercase=False)
        x, xv = vec.fit_transform([r["text"] for r in train]), vec.transform([r["text"] for r in val])
        for c in GRID_C:
            lr = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(x, y)
            p = lr.predict_proba(xv)[:, 1]
            key = (round(roc_auc_score(yv, p), 4), -log_loss(yv, p))
            if best is None or key > best[0]:
                best = (key, vec, lr, {"analyzer": an, "ngram_range": list(ng), "C": c, "val_auroc": key[0]})
    return best[1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kaggle", type=Path, default=ROOT / "name-that-llm" / "train.csv")
    ap.add_argument("--theses", type=Path, default=ROOT / "data" / "lpnu_theses" / "manifest.csv")
    a = ap.parse_args()
    extra = load(FINAL / "detection" / "human_extra.jsonl")
    external = {}  # Kaggle texts and thesis PDFs are not in git, so these checks run only if you have the files
    translations = ROOT / "data" / "kaggle_translation" / "nllb33_sent_uk_149_prompts.jsonl"
    if a.kaggle.exists() and translations.exists():
        from scripts.final_project.data import digest, kaggle_rows
        from scripts.final_project.kaggle_pair import select
        rows = select(kaggle_rows(a.kaggle), 149)
        tr = {r["id"]: r for r in load(translations)}
        if any(tr[r["id"]]["source_hash"] != digest(r["text"]) for r in rows):
            raise ValueError("Translations do not match the Kaggle CSV")
        external["kaggle_en"] = rows
        external["kaggle_uk_translation"] = [tr[r["id"]] for r in rows]
    if a.theses.exists() and (a.theses.parent / "pdfs").is_dir():
        from scripts.final_project.data import thesis_rows
        external["lpnu"] = thesis_rows(a.theses)
    summary = {}
    for name, split in (("tfidf", "detection"), ("tfidf_multi", "detection_multi")):
        train, val, test = (load(FINAL / split / f"{s}.jsonl") for s in ("train", "val", "test"))
        vec, lr, config = fit(train, val)
        score = lambda rows: lr.predict_proba(vec.transform([r["text"] for r in rows]))[:, 1]
        sets = {"": val + test + extra, "_qwen": load(ROOT / "data" / "qwen" / "generated.jsonl")}
        if split == "detection":
            sets["_mamay"] = load(FINAL / "detection_mamay" / "test.jsonl")
        for part, rows in sets.items():
            with open(OUT / "preds" / f"{name}{part}.jsonl", "w", encoding="utf-8") as f:
                for r, s in zip(rows, score(rows)):
                    f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")
        t = best_threshold(np.array([r["label"] == "ai" for r in val], int), score(val))
        summary[name] = {"n_train": len(train), "config": config, "threshold": t}
        for key, rows in external.items():
            flagged = int((score(rows) >= t).sum())
            summary[name][key] = {"n": len(rows), "above_threshold": flagged, "share": flagged / len(rows)}
        print(name, json.dumps(summary[name]), flush=True)
    out = OUT / "tfidf_external.json"
    if out.exists():  # keep saved results of the checks skipped above
        for name, saved in json.loads(out.read_text(encoding="utf-8")).items():
            for key in {"kaggle_en", "kaggle_uk_translation", "lpnu"} & saved.keys():
                summary[name].setdefault(key, saved[key])
    out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
