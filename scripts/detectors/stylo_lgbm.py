"""Detector 2: stylometric features + LightGBM.

Train on train, small grid over LGBM params tuned on val AUROC (tie-break log-loss),
refit best on train only, predict val/test/human_extra.
    .venv/bin/python -I scripts/detectors/stylo_lgbm.py
"""
import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from common import ANALYSIS, load_all, run_metrics, write_preds
from stylo_features import featurize

NAME = "stylo_lgbm"
D = load_all()
X = {s: pd.DataFrame([featurize(t) for t in D[s].text]) for s in D}
cols = list(X["train"].columns)
ytr, yva = D["train"].y.values, D["val"].y.values

GRID = dict(num_leaves=[7, 15], learning_rate=[0.03, 0.1], n_estimators=[200, 500],
            min_child_samples=[5, 20], colsample_bytree=[0.5, 0.8])
keys = list(GRID)
log, best = [], None
for vals in product(*GRID.values()):
    prm = dict(zip(keys, vals))
    aucs, lls = [], []
    for seed in (0, 1, 2):  # average seeds to reduce val noise
        m = lgb.LGBMClassifier(**prm, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                               random_state=seed, verbose=-1)
        m.fit(X["train"][cols], ytr)
        p = m.predict_proba(X["val"][cols])[:, 1]
        aucs.append(roc_auc_score(yva, p)); lls.append(log_loss(yva, p))
    auc, ll = float(np.mean(aucs)), float(np.mean(lls))
    log.append({**prm, "val_auroc": auc, "val_logloss": ll})
    key = (round(auc, 4), -ll)
    if best is None or key > best[0]:
        best = (key, prm)
print("BEST:", best)
prm = best[1]
model = lgb.LGBMClassifier(**prm, subsample=0.8, subsample_freq=1, reg_lambda=1.0, random_state=0, verbose=-1)
model.fit(X["train"][cols], ytr)

frames = [(D[s], model.predict_proba(X[s][cols])[:, 1]) for s in ["val", "test", "human_extra"]]
pp = write_preds(NAME, frames)

gain = model.booster_.feature_importance("gain")
split = model.booster_.feature_importance("split")
# direction: mean feature value AI vs human on train
tr = X["train"]
imp = sorted([{"feature": c, "gain": float(g), "splits": int(s),
               "mean_ai": float(tr.loc[ytr == 1, c].mean()), "mean_human": float(tr.loc[ytr == 0, c].mean())}
              for c, g, s in zip(cols, gain, split)], key=lambda d: -d["gain"])
ANALYSIS.mkdir(parents=True, exist_ok=True)
(ANALYSIS / "stylo_feature_importance.json").write_text(json.dumps(
    {"params": prm, "importance": imp, "tuning_log": sorted(log, key=lambda d: -d["val_auroc"])[:20]},
    ensure_ascii=False, indent=1), encoding="utf-8")
for d in imp[:20]:
    print(f"{d['feature']:22s} gain={d['gain']:.1f} AI={d['mean_ai']:.3f} H={d['mean_human']:.3f}")
run_metrics(pp)
