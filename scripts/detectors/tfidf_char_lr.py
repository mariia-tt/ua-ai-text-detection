"""Detector 1: TF-IDF char n-grams + Logistic Regression.

Train on train, tune (analyzer, ngram_range, C) on val by AUROC (tie-break: log-loss),
refit best config on train only, predict val/test/human_extra.
    .venv/bin/python -I scripts/detectors/tfidf_char_lr.py
"""
import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from common import ANALYSIS, load_all, platt_on_val, run_metrics, write_preds

NAME = "tfidf_char_lr"
D = load_all()
tr, va = D["train"], D["val"]

GRID_VEC = [("char_wb", (2, 5)), ("char_wb", (1, 4)), ("char", (2, 5)), ("char_wb", (3, 6))]
GRID_C = [0.1, 0.3, 1, 3, 10, 30, 100]


def make_vec(an, ng):
    return TfidfVectorizer(analyzer=an, ngram_range=ng, sublinear_tf=True, max_features=200_000,
                           min_df=2, lowercase=False)


log = []
best = None
for an, ng in GRID_VEC:
    vec = make_vec(an, ng)
    Xtr = vec.fit_transform(tr.text)
    Xva = vec.transform(va.text)
    for C in GRID_C:
        lr = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
        lr.fit(Xtr, tr.y)
        p = lr.predict_proba(Xva)[:, 1]
        auc, ll = roc_auc_score(va.y, p), log_loss(va.y, p)
        log.append({"analyzer": an, "ngram": list(ng), "C": C, "val_auroc": auc, "val_logloss": ll})
        print(f"{an} {ng} C={C}: val AUROC={auc:.4f} logloss={ll:.4f}")
        key = (round(auc, 4), -ll)
        if best is None or key > best[0]:
            best = (key, an, ng, C)

_, an, ng, C = best
print("BEST:", an, ng, C)
vec = make_vec(an, ng)
Xtr = vec.fit_transform(tr.text)
lr = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(Xtr, tr.y)

frames = [(D[s], lr.predict_proba(vec.transform(D[s].text))[:, 1]) for s in ["val", "test", "human_extra"]]
# LR on sparse tf-idf is under-confident (strong L2): Platt-calibrate "prob" on VAL; "score" stays raw
calib = platt_on_val(frames[0][1], D["val"].y.values)
pp = write_preds(NAME, frames, calib=calib)

# top features
names = np.array(vec.get_feature_names_out())
coef = lr.coef_[0]
o = np.argsort(coef)
top_ai = [{"ngram": names[i], "coef": float(coef[i])} for i in o[::-1][:30]]
top_h = [{"ngram": names[i], "coef": float(coef[i])} for i in o[:30]]
ANALYSIS.mkdir(parents=True, exist_ok=True)
(ANALYSIS / "tfidf_top_features.json").write_text(json.dumps(
    {"config": {"analyzer": an, "ngram_range": list(ng), "C": C, "n_features": len(names)},
     "top_ai": top_ai, "top_human": top_h, "tuning_log": log}, ensure_ascii=False, indent=1), encoding="utf-8")
print("AI:", [t["ngram"] for t in top_ai[:15]])
print("HUMAN:", [t["ngram"] for t in top_h[:15]])
run_metrics(pp)
