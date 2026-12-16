"""Detectors behind the web demo (app.py): TF-IDF char n-grams + LR and stylometry + LightGBM.

Both use the configuration selected on val in scripts/detectors (tfidf_char_lr, stylo_lgbm),
are trained on the train split only and saved to models/app_detectors.joblib.
Thresholds never look at test:
  - "balanced": best val macro-F1 (same rule as results/metrics);
  - "strict":   1% FPR on val humans + human_extra (texts the models never saw).
Test metrics are computed once at build time and shown in the app.

    python -m scripts.app.detectors          # build (about a minute on CPU)
"""
import re
from collections import defaultdict

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from scripts.detectors.common import ROOT, load_all
from scripts.detectors.stylo_features import featurize

MODEL_PATH = ROOT / "models" / "app_detectors.joblib"
TFIDF_PARAMS = dict(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, max_features=200_000,
                    min_df=2, lowercase=False)
LGBM_PARAMS = dict(num_leaves=15, learning_rate=0.1, n_estimators=500, min_child_samples=5,
                   colsample_bytree=0.8, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                   random_state=0, verbose=-1)
MIN_WORDS = 60  # shortest texts in the benchmark are ~80 words; below this scores are unreliable


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(raw, y):
    """Logistic calibration of raw P(AI), fitted on val."""
    return LogisticRegression().fit(_logit(raw).reshape(-1, 1), y)


def calibrate(platt, raw):
    return platt.predict_proba(_logit(np.asarray(raw, float)).reshape(-1, 1))[:, 1]


def _balanced_threshold(y, p):
    grid = np.unique(p)
    scores = [f1_score(y, p >= t, average="macro") for t in grid]
    return float(grid[int(np.argmax(scores))])


def _strict_threshold(human_scores, fpr=0.01):
    return float(np.quantile(human_scores, 1 - fpr, method="higher"))


def _test_metrics(y, p, t_bal, t_strict):
    ai, hum = p[y == 1], p[y == 0]
    return {"auroc": float(roc_auc_score(y, p)),
            "macro_f1": float(f1_score(y, p >= t_bal, average="macro")),
            "recall_balanced": float((ai >= t_bal).mean()), "fpr_balanced": float((hum >= t_bal).mean()),
            "recall_strict": float((ai >= t_strict).mean()), "fpr_strict": float((hum >= t_strict).mean()),
            "n_test": int(len(y))}


def build(path=MODEL_PATH):
    D = load_all()
    y = {s: D[s].y.values for s in D}
    text = {s: D[s].text.tolist() for s in D}
    n_calib = int((y["val"] == 0).sum() + len(text["human_extra"]))

    def fit_eval(raw):
        platt = fit_platt(raw["val"], y["val"])
        p = {s: calibrate(platt, raw[s]) for s in raw}
        t_bal = _balanced_threshold(y["val"], p["val"])
        t_strict = _strict_threshold(np.concatenate([p["val"][y["val"] == 0], p["human_extra"]]))
        return {"platt": platt, "t_balanced": t_bal, "t_strict": t_strict,
                "test": _test_metrics(y["test"], p["test"], t_bal, t_strict), "n_calib_humans": n_calib}

    vec = TfidfVectorizer(**TFIDF_PARAMS)
    lr = LogisticRegression(C=30, class_weight="balanced", max_iter=5000)
    lr.fit(vec.fit_transform(text["train"]), y["train"])
    tf_raw = {s: lr.predict_proba(vec.transform(text[s]))[:, 1] for s in ("val", "test", "human_extra")}
    tfidf = fit_eval(tf_raw)
    tfidf.update(vec=vec, lr=lr, ngrams={j: g for g, j in vec.vocabulary_.items()})

    X = {s: pd.DataFrame([featurize(t) for t in text[s]]) for s in D}
    cols = list(X["train"].columns)
    gbm = lgb.LGBMClassifier(**LGBM_PARAMS).fit(X["train"][cols], y["train"])
    st_raw = {s: gbm.predict_proba(X[s][cols])[:, 1] for s in ("val", "test", "human_extra")}
    stylo = fit_eval(st_raw)
    tr = X["train"]
    stylo.update(gbm=gbm, cols=cols,
                 mean_ai=tr.loc[y["train"] == 1, cols].mean().to_dict(),
                 mean_human=tr.loc[y["train"] == 0, cols].mean().to_dict())

    examples = {lab: D["test"].loc[D["test"].label == lab].iloc[0].text for lab in ("human", "ai")}
    bundle = {"tfidf": tfidf, "stylo": stylo, "examples": examples}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def load(path=MODEL_PATH):
    return joblib.load(path) if path.exists() else build(path)


def verdict(p, det):
    if p >= det["t_strict"]:
        return "ai"
    if p >= det["t_balanced"]:
        return "likely_ai"
    return "human"


def score_tfidf(det, text):
    """P(AI) and per-character contribution (log-odds) of the n-grams found in the text."""
    x = det["vec"].transform([text])
    p = float(calibrate(det["platt"], [det["lr"].predict_proba(x)[0, 1]])[0])
    coef = det["lr"].coef_[0]
    vocab = det["vec"].vocabulary_
    cols = x.indices
    weight = {c: coef[c] * v for c, v in zip(cols, x.data)}  # contribution of each n-gram to the logit
    lo, hi = TFIDF_PARAMS["ngram_range"]
    spans = defaultdict(list)
    norm = re.sub(r"\s\s+", " ", text)  # the vectorizer collapses whitespace runs
    for n in range(lo, hi + 1):
        for i in range(len(norm) - n + 1):
            j = vocab.get(norm[i:i + n])
            if j is not None and j in weight:
                spans[j].append(i)
    char = np.zeros(len(norm))
    for j, starts in spans.items():
        g = len(det["ngrams"][j])
        share = weight[j] / len(starts) / g  # spread the n-gram weight over its occurrences and characters
        for i in starts:
            char[i:i + g] += share
    ranked = sorted(weight.items(), key=lambda kv: kv[1])
    top = lambda items: [{"ngram": det["ngrams"][j], "weight": float(w), "count": len(spans.get(j, []))}
                         for j, w in items]
    return {"p": p, "text": norm, "char": char,
            "top_ai": top([kv for kv in ranked[::-1] if kv[1] > 0][:12]),
            "top_human": top([kv for kv in ranked if kv[1] < 0][:12])}


def score_stylo(det, text):
    """P(AI) and per-feature contributions (LightGBM SHAP values, log-odds)."""
    f = featurize(text)
    row = pd.DataFrame([f])[det["cols"]]
    p = float(calibrate(det["platt"], [det["gbm"].predict_proba(row)[0, 1]])[0])
    contrib = det["gbm"].predict(row, pred_contrib=True)[0][:-1]
    feats = [{"feature": c, "label": feature_label(c), "value": float(f[c]), "contrib": float(v),
              "mean_ai": det["mean_ai"][c], "mean_human": det["mean_human"][c]}
             for c, v in zip(det["cols"], contrib) if abs(v) > 1e-9]
    feats.sort(key=lambda d: -abs(d["contrib"]))
    return {"p": p, "features": feats, "n_words": f["n_words"]}


LABELS = {
    "n_words": "кількість слів", "n_sents": "кількість речень",
    "sent_len_mean": "середня довжина речення (слів)", "sent_len_std": "розкид довжини речень",
    "sent_len_max": "найдовше речення (слів)", "word_len_mean": "середня довжина слова",
    "word_len_std": "розкид довжини слів", "long_word_share": "частка довгих слів (10+ літер)",
    "ttr": "лексичне різноманіття (TTR)", "mtld": "лексичне різноманіття (MTLD)",
    "hapax_ratio": "частка слів, що трапились один раз", "n_paragraphs": "кількість абзаців",
    "para_len_mean": "середня довжина абзацу", "cap_word_share": "частка слів з великої літери",
    "digit_share": "частка цифр", "upper_char_share": "частка великих літер",
    "latin_char_share": "частка латиниці", "fw_total": "службові слова (усього)",
    "llm_total": "«LLM-маркери» (усього)", "sent_start_conj": "речення, що починаються зі сполучника",
    "p_ellipsis3": "три крапки «...» на 100 слів", "p_apostrophe_ascii": "апостроф ' на 100 слів",
    "p_apostrophe_typo": "апостроф ’/ʼ на 100 слів",
}
PUNCT_NAMES = {"dot": "крапка", "comma": "кома", "semicolon": "крапка з комою", "colon": "двокрапка",
               "emdash": "довге тире —", "endash": "середнє тире –", "hyphen": "дефіс -",
               "excl": "знак оклику", "quest": "знак питання", "laquo": "лапки «", "raquo": "лапки »",
               "dquote": "лапки \"", "lparen": "дужка (", "rparen": "дужка )", "ellipsis": "три крапки …"}


def feature_label(c):
    if c in LABELS:
        return LABELS[c]
    if c.startswith("p_"):
        return f"{PUNCT_NAMES.get(c[2:], c[2:])} на 100 слів"
    if c.startswith("fw_"):
        return f"слово «{c[3:]}» на 100 слів"
    if c.startswith("llm_"):
        return f"маркер «{c[4:].replace('_', ' ')}» на 100 слів"
    return c


if __name__ == "__main__":
    b = build()
    for k in ("tfidf", "stylo"):
        d = b[k]
        print(k, {m: round(v, 3) for m, v in d["test"].items()},
              f"t_balanced={d['t_balanced']:.3f} t_strict={d['t_strict']:.3f}")
    print(MODEL_PATH)
