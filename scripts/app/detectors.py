"""Detectors behind the web demo (app.py).

The verdict is the mean of two standardised scores: TF-IDF char n-grams + LogReg and the fine-tuned
mDeBERTa (final_mdeberta_multi), both trained on Claude + MamayLM. mDeBERTa reads the whole text in
384-token chunks (mean score; chosen over "first chunk only" on val). Without the mDeBERTa checkpoint
(models/final_mdeberta_multi_best_trainable.pt, ~1.1 GB, not in git) the demo uses TF-IDF alone, with
its own thresholds. Stylometry + LightGBM only describes the style; it does not vote.

Thresholds never look at test. They are quantiles of the scores of human texts no model was trained on
(val humans + human_extra): "ai" = 1% of them are flagged, "likely_ai" = 5%.

    python -m scripts.app.detectors            # build models/app_detectors.joblib (about 30 s on CPU)
    python -m scripts.app.detectors --rescore  # also re-score the splits with mDeBERTa (GPU, about 3 min)
"""
import argparse
import json
import re
from collections import defaultdict

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from scripts.detectors.common import ROOT, _load
from scripts.detectors.stylo_features import SENT_SPLIT, featurize, words_of

VERSION = 4  # bump when the bundle layout changes: old models/app_detectors.joblib files are rebuilt
MODEL_PATH = ROOT / "models" / "app_detectors.joblib"
MDEBERTA = "microsoft/mdeberta-v3-base"
CHECKPOINT = ROOT / "models" / "final_mdeberta_multi_best_trainable.pt"
CHUNK_SCORES = ROOT / "results" / "gpu" / "app" / "mdeberta_chunks.json"
MAX_LEN = 384  # as in training
# Selected on val of detection_multi by scripts/evaluation/eval_tfidf_generators.py
TFIDF_PARAMS = dict(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, max_features=200_000,
                    min_df=2, lowercase=False)
TFIDF_C = 10
LGBM_PARAMS = dict(num_leaves=15, learning_rate=0.1, n_estimators=500, min_child_samples=5,
                   colsample_bytree=0.8, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                   random_state=0, verbose=-1)
MIN_WORDS = 60  # no verdict below this
FULL_WORDS = 130  # shortest training texts; between the two, AI texts are missed more often
PASSAGE_WORDS = 50  # passages in the mDeBERTa explanation (val AUROC of single passages: 0.90)
FPR_AI, FPR_LIKELY = 0.01, 0.05
GENERATORS = {"claude": "Claude", "mamay": "MamayLM", "qwen": "Qwen"}
DOMAINS = ("news", "fiction", "wikipedia", "court")


# ---------- input checks ----------

def check_input(text):
    """None if the text can be scored, else "empty" | "short" | "language"."""
    if not text.strip():
        return "empty"
    low = text.lower()
    letters = sum(c.isalpha() for c in low)
    if not letters:
        return "language"
    share = lambda chars: sum(c in chars for c in low) / letters
    cyrillic = sum("а" <= c <= "я" or c in "іїєґё" for c in low) / letters
    # every benchmark text has >= 3.4% of іїєґ and <= 0.4% of ыэъё
    if len(words_of(text)) >= 8 and (cyrillic < 0.5 or share("іїєґ") < 0.02 or share("ыэъё") > 0.01):
        return "language"
    return "short" if len(words_of(text)) < MIN_WORDS else None


# ---------- data ----------

def load_sets():
    final = ROOT / "data" / "final"
    multi = {s: _load(final / "detection_multi" / f"{s}.jsonl") for s in ("train", "val", "test")}
    by_gen = lambda prefix: [r for r in multi["test"] if (r.get("generator") or "").lower().startswith(prefix)]
    return {"train": multi["train"], "val": multi["val"],
            "human_extra": _load(final / "detection" / "human_extra.jsonl"),
            "human": [r for r in multi["test"] if r["label"] == "human"],
            "claude": by_gen("claude"), "mamay": by_gen("mamay"),
            "qwen": _load(ROOT / "data" / "qwen" / "generated.jsonl")}


def load_examples():
    """Test texts for the example buttons: no model was trained on them."""
    D = load_sets()
    return {k: [r["text"] for r in D[k]] for k in ("human", *GENERATORS)}


# ---------- mDeBERTa ----------

class Mdeberta:
    def __init__(self):
        import torch
        from scripts.detectors.finetune_classifier import load_checkpoint
        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.tok = load_checkpoint(MDEBERTA, CHECKPOINT, self.dev, require_all=True)

    def ids(self, text):
        return self.tok(text, add_special_tokens=False, verbose=False)["input_ids"]

    def chunks(self, n_tokens):
        """Token ranges of the 384-token chunks; the last one is aligned to the end of the text."""
        n = MAX_LEN - 2
        starts = [0] if n_tokens <= n else [*range(0, n_tokens - n, n), n_tokens - n]
        return [(s, min(s + n, n_tokens)) for s in starts]

    def logit(self, ids):
        torch = self.torch
        x = torch.tensor([[self.tok.cls_token_id, *ids, self.tok.sep_token_id]], device=self.dev)
        with torch.no_grad():  # FP32 everywhere, so CPU and GPU give the same score
            z = self.model(input_ids=x, attention_mask=torch.ones_like(x)).logits.float()[0]
        return float(z[1] - z[0])

    def score(self, text):
        """Mean log-odds over the chunks."""
        ids = self.ids(text)
        return float(np.mean([self.logit(ids[a:b]) for a, b in self.chunks(len(ids))]))


def load_mdeberta():
    """(model, None), or (None, reason) when the demo has to run on TF-IDF alone."""
    if not CHECKPOINT.exists():
        return None, f"немає файлу models/{CHECKPOINT.name}"
    try:
        return Mdeberta(), None
    except Exception as e:  # no torch, no base model in the HF cache, CUDA out of memory...
        return None, f"модель не завантажилась ({type(e).__name__}: {str(e)[:200]})"


def rescore():
    """mDeBERTa scores of every split, saved so that the bundle can be built without a GPU."""
    model, why = load_mdeberta()
    if model is None:
        raise SystemExit(f"mDeBERTa: {why}")
    D = load_sets()
    scores = {r["id"]: model.score(r["text"]) for s in D if s != "train" for r in D[s]}
    # cut-offs for single passages, from human texts outside training and val AI texts
    rate = lambda rows: [model.score(r["text"][a:b]) for r in rows for a, b in passages(r["text"])]
    human = rate([r for r in D["val"] if r["label"] == "human"] + D["human_extra"])
    ai = rate([r for r in D["val"] if r["label"] == "ai"])
    cuts = {"human_p95": float(np.quantile(human, 0.95)), "human_p80": float(np.quantile(human, 0.80)),
            "ai_p5": float(np.quantile(ai, 0.05)), "ai_p1": float(np.quantile(ai, 0.01))}
    CHUNK_SCORES.parent.mkdir(parents=True, exist_ok=True)
    CHUNK_SCORES.write_text(json.dumps({"detector": "final_mdeberta_multi", "max_len": MAX_LEN,
                                        "aggregate": "mean", "passage_cuts": cuts, "scores": scores}, indent=0) + "\n", encoding="utf-8")


# ---------- build ----------

def _fit_scale(score, D):
    """Thresholds, a 0-1 display scale and test metrics for one detector. score: rows -> array."""
    val = score(D["val"])
    y = np.array([r["label"] == "ai" for r in D["val"]], int)
    humans = np.concatenate([val[y == 0], score(D["human_extra"])])
    t_ai, t_likely = (float(np.quantile(humans, 1 - f, method="higher")) for f in (FPR_AI, FPR_LIKELY))
    platt = LogisticRegression(class_weight="balanced").fit(val.reshape(-1, 1), y)
    det = {"platt": platt, "t_ai": t_ai, "t_likely": t_likely, "n_calib_humans": len(humans)}
    h, extra = score(D["human"]), score(D["human_extra"])
    dom = np.array([r["domain"] for r in D["human_extra"]])
    det["test"] = {
        "n_human": len(h), "fpr_ai": float((h >= t_ai).mean()), "fpr_likely": float((h >= t_likely).mean()),
        "generators": {g: {"n": len(D[g]), "auroc": float(roc_auc_score(
            np.r_[np.zeros(len(h)), np.ones(len(D[g]))], np.r_[h, score(D[g])])),
            "recall_ai": float((score(D[g]) >= t_ai).mean()),
            "recall_likely": float((score(D[g]) >= t_likely).mean())} for g in GENERATORS}}
    # same texts as the thresholds, so this shows how the 1% / 5% split between domains, not a test result
    det["domain_fpr"] = {d: {"n": int((dom == d).sum()), "ai": float((extra[dom == d] >= t_ai).mean()),
                             "likely": float((extra[dom == d] >= t_likely).mean())} for d in DOMAINS}
    return det


def build(path=MODEL_PATH):
    D = load_sets()
    text = lambda rows: [r["text"] for r in rows]
    y = np.array([r["label"] == "ai" for r in D["train"]], int)

    vec = TfidfVectorizer(**TFIDF_PARAMS)
    lr = LogisticRegression(C=TFIDF_C, class_weight="balanced", max_iter=5000)
    x = vec.fit_transform(text(D["train"]))
    lr.fit(x, y)
    share = lambda rows: np.asarray((rows > 0).mean(axis=0)).ravel()  # share of texts that contain each n-gram
    tf = {r["id"]: s for k in D if k != "train"
          for r, s in zip(D[k], lr.decision_function(vec.transform(text(D[k]))))}
    tf_score = lambda rows: np.array([tf[r["id"]] for r in rows])
    tfidf = {**_fit_scale(tf_score, D), "vec": vec, "lr": lr,
             "share_ai": share(x[y == 1]), "share_human": share(x[y == 0]), "ngrams": {j: g for g, j in vec.vocabulary_.items()}}

    saved = json.loads(CHUNK_SCORES.read_text(encoding="utf-8"))
    db = saved["scores"]
    db_score = lambda rows: np.array([db[r["id"]] for r in rows])
    mdeberta = {**_fit_scale(db_score, D), "passage_cuts": saved["passage_cuts"]}
    norm = [(float(f(D["val"]).mean()), float(f(D["val"]).std())) for f in (tf_score, db_score)]
    pair = {**_fit_scale(lambda rows: combine(norm, tf_score(rows), db_score(rows)), D), "norm": norm}

    X = pd.DataFrame([featurize(t) for t in text(D["train"])])
    cols = list(X.columns)
    stylo = {"gbm": lgb.LGBMClassifier(**LGBM_PARAMS, class_weight="balanced").fit(X, y), "cols": cols,
             "mean_ai": X[y == 1].mean().to_dict(), "mean_human": X[y == 0].mean().to_dict()}

    bundle = {"version": VERSION, "tfidf": tfidf, "mdeberta": mdeberta, "pair": pair, "stylo": stylo}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def load(path=MODEL_PATH):
    if path.exists():
        bundle = joblib.load(path)
        if bundle.get("version") == VERSION:
            return bundle
    return build(path)


# ---------- scoring ----------

def combine(norm, tfidf_score, mdeberta_score):
    """Mean of the two scores after standardising each on val."""
    return sum((s - mu) / sd for s, (mu, sd) in zip((tfidf_score, mdeberta_score), norm)) / 2


def verdict(score, det):
    return "ai" if score >= det["t_ai"] else "likely_ai" if score >= det["t_likely"] else "human"


def scale(score, det):
    """Score on a 0-100 scale for display: every detector has "likely_ai" from 50 and "ai" from 75."""
    p = lambda z: float(det["platt"].predict_proba([[z]])[0, 1])
    return float(np.interp(p(score), [0, p(det["t_likely"]), p(det["t_ai"]), 1], [0, 50, 75, 100]))


def _collapse(text):
    """The vectorizer's whitespace normalisation, plus the original index of every kept character."""
    chars, index, last = [], [], 0
    for m in re.finditer(r"\s\s+", text):
        chars.append(text[last:m.start()] + " ")
        index += range(last, m.start() + 1)
        last = m.end()
    chars.append(text[last:])
    index += range(last, len(text))
    return "".join(chars), index


def score_tfidf(det, text):
    """Log-odds and the contribution of every word of the original text."""
    x = det["vec"].transform([text])
    coef = det["lr"].coef_[0]
    vocab = det["vec"].vocabulary_
    weight = {c: coef[c] * v for c, v in zip(x.indices, x.data)}  # contribution of each n-gram to the logit
    norm, index = _collapse(text)
    lo, hi = TFIDF_PARAMS["ngram_range"]
    spans = defaultdict(list)
    for n in range(lo, hi + 1):
        for i in range(len(norm) - n + 1):
            j = vocab.get(norm[i:i + n])
            if j in weight:
                spans[j].append(i)
    part = np.zeros(len(norm))
    for j, starts in spans.items():
        g = len(det["ngrams"][j])
        share = weight[j] / len(starts) / g  # spread the n-gram weight over its occurrences and characters
        for i in starts:
            part[i:i + g] += share
    char = np.zeros(len(text))
    char[index] = part
    words = word_weights(text, char)
    return {"score": float(det["lr"].decision_function(x)[0]), "words": words,
            "ai": word_reasons(det, text, words, weight, 1), "human": word_reasons(det, text, words, weight, -1)}


def word_weights(text, char):
    """(start, end, weight) of every word: its own characters plus half of the gap on each side."""
    total = np.concatenate([[0.0], np.cumsum(char)])
    spans = [m.span() for m in re.finditer(r"\w+(?:[-'’ʼ]\w+)*", text)]
    out = []
    for k, (a, b) in enumerate(spans):
        left = total[a] - total[spans[k - 1][1] if k else 0]
        right = total[spans[k + 1][0] if k + 1 < len(spans) else len(text)] - total[b]
        out.append((a, b, float(total[b] - total[a] + left / (2 if k else 1)
                                + right / (2 if k + 1 < len(spans) else 1))))
    return out


def word_reasons(det, text, words, weight, sign, n=6):
    """The n different words that pull most towards AI (sign 1) or human (-1). Each comes with its strongest
    piece of 3-5 characters and the share of AI and human training texts that contain the piece."""
    total, places = defaultdict(float), defaultdict(list)
    for a, b, w in words:
        if b - a > 2:  # "у", "на" and the like tell the reader nothing
            total[text[a:b].lower()] += sign * w
            places[text[a:b].lower()].append((a, b))
    out = []
    for word in sorted(total, key=total.get, reverse=True):
        if total[word] <= 0 or len(out) == n:
            break
        pieces = [(sign * weight[j], j, a, b, i) for a, b in places[word] for k in (3, 4, 5)
                  for i in range(a, b - k + 1)
                  if (j := det["vec"].vocabulary_.get(text[i:i + k])) in weight]
        if not pieces:
            continue
        _, j, a, b, i = max(pieces)
        ai, human = float(det["share_ai"][j]), float(det["share_human"][j])
        if sign * (ai - human) > 0:  # rarely the weight and the plain frequency disagree: such a word explains nothing
            end = i + len(det["ngrams"][j])
            out.append({"word": word, "parts": (text[a:i], text[i:end], text[end:b]), "ai": ai, "human": human})
    return out


# "ч. 3 ст. 349", "м. Київ", "Т. Шевченко": a period after these does not end a sentence
ABBREV = re.compile(r"(?:^|[\s(«])(?:[А-ЯІЇЄҐ]|ст|ч|п|пп|м|с|вул|буд|кв|обл|р|рр|ім|див|напр|т|стор|грн|тис|млн|год|хв)\.\s+$")


def sentences(text):
    """(start, end) of sentences; line breaks also split, so headings and dialogue lines stand alone."""
    cuts = sorted({0, len(text), *(m.end() for m in SENT_SPLIT.finditer(text)
                                       if not ABBREV.search(text[max(0, m.start() - 8):m.end()])),
                   *(m.end() for m in re.finditer(r"\n+", text))})
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if text[a:b].strip()]


def passages(text, limit=None):
    """(start, end) of consecutive sentences grouped into passages of at least PASSAGE_WORDS words."""
    out, start, n = [], None, 0
    for a, b in sentences(text):
        start = a if start is None else start
        n += len(words_of(text[a:b]))
        if n >= PASSAGE_WORDS:
            out.append((start, b))
            start, n = None, 0
    if start is not None:  # a short tail joins the last passage
        out[-1:] = [(out[-1][0] if out else start, len(text))]
    return out[:limit]


def passage_levels(model, text, cuts, limit=40):
    """(start, end, level) for every passage scored on its own: 2 / 1 = like AI, -1 / -2 = like human, 0 = unclear."""
    out = []
    for a, b in passages(text, limit):
        z = model.score(text[a:b])
        level = (2 if z >= cuts["human_p95"] else 1 if z >= cuts["human_p80"] else
                 -2 if z < cuts["ai_p1"] else -1 if z < cuts["ai_p5"] else 0)
        out.append((a, b, level))
    return out


def style_features(det, text):
    """Style features by their LightGBM SHAP contribution, largest first."""
    f = featurize(text)
    contrib = det["gbm"].predict(pd.DataFrame([f])[det["cols"]], pred_contrib=True)[0][:-1]
    feats = [{"label": feature_label(c), "value": float(f[c]), "contrib": float(v),
              "mean_ai": det["mean_ai"][c], "mean_human": det["mean_human"][c]}
             for c, v in zip(det["cols"], contrib) if abs(v) > 1e-9]
    return sorted(feats, key=lambda d: -abs(d["contrib"]))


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rescore", action="store_true", help="re-score the splits with the mDeBERTa checkpoint")
    if ap.parse_args().rescore:
        rescore()
    b = build()
    for k in ("pair", "tfidf", "mdeberta"):
        t = b[k]["test"]
        print(k, f"FPR {t['fpr_ai']:.3f}/{t['fpr_likely']:.3f}",
              {g: f"{v['auroc']:.3f} {v['recall_ai']:.2f}/{v['recall_likely']:.2f}" for g, v in t["generators"].items()},
              {d: f"{v['ai']:.2f}/{v['likely']:.2f}" for d, v in b[k]["domain_fpr"].items()})
    print(MODEL_PATH)
