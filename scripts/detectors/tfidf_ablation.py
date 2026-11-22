"""Is TF-IDF's AUROC 0.995 driven by typographic / temporal artefacts?

Same detector (char 2-5 TF-IDF + LogReg, C=30, best config of tfidf_char_lr.py), trained on train,
evaluated on test, with progressively stronger text normalisation:
  orig            raw text
  typo            unify dashes, quotes, apostrophes, ellipsis, spaces around hyphen-dashes, whitespace
  typo+digits     + every digit -> 0  (removes "202x" vs "201x" year signal)
  letters_only    lowercase, keep only letters and single spaces (no punctuation, no digits at all)
  words_letters   word 1-2 grams on letters_only text (content / function words only)
Writes results/analysis/tfidf_ablation.json
"""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DET = ROOT / "data" / "final" / "detection"


def load(s):
    return [json.loads(l) for l in open(DET / f"{s}.jsonl", encoding="utf-8") if l.strip()]


def typo(t):
    t = re.sub(r"[‒–—―−]", "—", t)          # all dashes -> em dash
    t = re.sub(r"(?<=\s)-(?=\s)", "—", t)                             # " - " used as a dash
    t = re.sub(r"[\"“”„‟«»]", "\"", t)            # all double quotes -> "
    t = re.sub(r"[‘’ʼ`´]", "'", t)           # all apostrophes -> '
    t = re.sub(r"\.{2,}|…", "…", t)                              # .. / ... -> …
    t = re.sub(r"[ \t ]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t)
    return t.strip()


def digits(t):
    return re.sub(r"\d", "0", typo(t))


def letters(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]|\d|_", " ", t.lower())).strip()


VARIANTS = {
    "orig": (lambda t: t, "char", (2, 5)),
    "typo": (typo, "char", (2, 5)),
    "typo+digits": (digits, "char", (2, 5)),
    "letters_only": (letters, "char", (2, 5)),
    "words_letters": (letters, "word", (1, 2)),
}


def main():
    tr, te = load("train"), load("test")
    ytr = np.array([r["label"] == "ai" for r in tr], int)
    yte = np.array([r["label"] == "ai" for r in te], int)
    mode = np.array([r["mode"] for r in te])
    out = {}
    for name, (fn, an, ng) in VARIANTS.items():
        vec = TfidfVectorizer(analyzer=an, ngram_range=ng, sublinear_tf=True, max_features=200_000,
                              min_df=2, lowercase=False)
        Xtr = vec.fit_transform([fn(r["text"]) for r in tr])
        Xte = vec.transform([fn(r["text"]) for r in te])
        lr = LogisticRegression(C=30, max_iter=5000, class_weight="balanced").fit(Xtr, ytr)
        s = lr.decision_function(Xte)
        res = {"auroc": roc_auc_score(yte, s)}
        for m in ["zero_shot", "few_shot"]:
            k = (mode == "human") | (mode == m)
            res[f"auroc_{m}"] = roc_auc_score(yte[k], s[k])
        names = np.array(vec.get_feature_names_out())
        o = np.argsort(lr.coef_[0])
        res["top_ai"] = names[o[::-1][:15]].tolist()
        res["top_human"] = names[o[:15]].tolist()
        out[name] = res
        print(f"{name:14s} AUROC {res['auroc']:.3f}  zs {res['auroc_zero_shot']:.3f}  fs {res['auroc_few_shot']:.3f}")
        print("   AI:", res["top_ai"][:10])
        print("   HU:", res["top_human"][:10])
    (ROOT / "results" / "analysis" / "tfidf_ablation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
