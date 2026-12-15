"""E2: cross-generator evaluation, Claude Sonnet <-> MamayLM-27B, all 4 domains.

Test set = test-split humans + Claude AI test texts + MamayLM AI test texts of the same pairs.

A. Trainable baselines (TF-IDF char 2-5 + LogReg C=30; stylometry + LightGBM with the tuned params),
   trained on train humans + AI from {Claude, MamayLM, both}; plus TF-IDF trained on all
   4 Claude domains (= main-table setup). AUROC on humans vs each generator.
B. Fixed detectors already scored (trained on Claude / pre-trained / zero-shot): AUROC humans vs each
   generator, and recall on AI texts at the threshold that was tuned on the Claude val split.

Also: MamayLM subset with len_ok_15 (length within ±15%), by mode.
Writes results/analysis/cross_generator.json and results/cross_generator_tables.md
"""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from scripts.detectors.stylo_features import featurize

ROOT = Path(__file__).resolve().parents[2]

DET, DETM = ROOT / "data" / "final" / "detection", ROOT / "data" / "final" / "detection_mamay"
DOMS = {"news", "fiction", "wikipedia", "court"}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def part(split):
    c = [r for r in load(DET / f"{split}.jsonl") if r["domain"] in DOMS]
    m = load(DETM / f"{split}.jsonl")
    return ([r for r in c if r["label"] == "human"], [r for r in c if r["label"] == "ai"], m)


def auc(h_scores, a_scores):
    y = np.r_[np.zeros(len(h_scores)), np.ones(len(a_scores))]
    return float(roc_auc_score(y, np.r_[h_scores, a_scores]))


def report(sc, H, C, M):
    """sc: dict id -> score. Returns AUROCs vs Claude / vs MamayLM (+ subsets)."""
    h = [sc[r["id"]] for r in H]
    out = {"vs_claude": auc(h, [sc[r["id"]] for r in C]), "vs_mamay": auc(h, [sc[r["id"]] for r in M])}
    for mo in ["zero_shot", "few_shot"]:
        out[f"vs_claude_{mo}"] = auc(h, [sc[r["id"]] for r in C if r["mode"] == mo])
        out[f"vs_mamay_{mo}"] = auc(h, [sc[r["id"]] for r in M if r["mode"] == mo])
    out["vs_mamay_len_ok"] = auc(h, [sc[r["id"]] for r in M if r.get("len_ok_15")])
    out["n_mamay_len_ok"] = sum(bool(r.get("len_ok_15")) for r in M)
    return out


def tfidf_scores(train_rows, score_rows):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, max_features=200_000,
                          min_df=2, lowercase=False)
    X = vec.fit_transform([r["text"] for r in train_rows])
    lr = LogisticRegression(C=30, max_iter=5000, class_weight="balanced").fit(
        X, [r["label"] == "ai" for r in train_rows])
    s = lr.decision_function(vec.transform([r["text"] for r in score_rows]))
    return {r["id"]: float(v) for r, v in zip(score_rows, s)}


def stylo_scores(train_rows, score_rows, feats):
    import lightgbm as lgb
    import pandas as pd
    prm = json.loads((ROOT / "results" / "analysis" / "stylo_feature_importance.json").read_text())["params"]
    Xtr = pd.DataFrame([feats[r["id"]] for r in train_rows])
    Xte = pd.DataFrame([feats[r["id"]] for r in score_rows])[Xtr.columns]
    m = lgb.LGBMClassifier(**prm, random_state=42, verbose=-1).fit(Xtr, [r["label"] == "ai" for r in train_rows])
    return {r["id"]: float(v) for r, v in zip(score_rows, m.predict_proba(Xte)[:, 1])}


def main():
    trH, trC, trM = part("train")
    teH, teC, teM = part("test")
    test_rows = teH + teC + teM
    res = {"n_test": {"human": len(teH), "claude": len(teC), "mamay": len(teM)}, "A": {}, "B": {}}

    # ---- A. trainable baselines
    feats = {r["id"]: featurize(r["text"]) for r in trH + trC + trM + test_rows}
    train_sets = {"Claude": trH + trC, "MamayLM": trH + trM, "Claude+MamayLM": trH + trC + trM}
    for tname, rows in train_sets.items():
        res["A"][f"TF-IDF, train {tname}"] = report(tfidf_scores(rows, test_rows), teH, teC, teM)
        res["A"][f"Стилометрія, train {tname}"] = report(stylo_scores(rows, test_rows, feats), teH, teC, teM)
    all4 = load(DET / "train.jsonl")
    res["A"]["TF-IDF, train Claude (4 домени)"] = report(tfidf_scores(all4, test_rows), teH, teC, teM)

    # ---- B. fixed detectors (trained on Claude / pretrained / zero-shot)
    fixed = {"XLM-R-base (fine-tune на Claude)": ("xlmr_base", "xlmr_base_mamay"),
             "ukr-roberta-base (1 епоха, на Claude)": ("ukr_roberta_base", "ukr_roberta_base_mamay"),
             "HF bibbbu multilingual": ("hf_bibbbu_xlmr", "hf_bibbbu_xlmr_mamay"),
             "Binoculars (Qwen2.5-0.5B)": ("binoculars_qwen2.5-0.5b", "binoculars_qwen2.5-0.5b_mamay"),
             "Fast-DetectGPT (Qwen2.5-0.5B)": ("fastdetectgpt_qwen2.5-0.5b", "fastdetectgpt_qwen2.5-0.5b_mamay")}
    P = ROOT / "results" / "preds"
    for name, (base, mam) in fixed.items():
        if not (P / f"{mam}.jsonl").exists():
            print("skip (no preds yet):", name)
            continue
        sc = {r["id"]: float(r["score"]) for f in (base, mam) for r in load(P / f"{f}.jsonl")}
        missing = sum(r["id"] not in sc for r in teH + teC + teM)
        if missing:
            print(f"skip ({missing} test texts without preds, rerun {mam} on the current split):", name)
            continue
        out = report(sc, teH, teC, teM)
        t = json.loads((ROOT / "results" / "metrics" / f"{base}.json").read_text())["threshold"]
        out["threshold_from_claude_val"] = t
        out["recall_claude"] = float(np.mean([sc[r["id"]] >= t for r in teC]))
        out["recall_mamay"] = float(np.mean([sc[r["id"]] >= t for r in teM]))
        out["fpr_human"] = float(np.mean([sc[r["id"]] >= t for r in teH]))
        res["B"][name] = out

    (ROOT / "results" / "analysis" / "cross_generator.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    f = lambda x: f"{x:.3f}"
    L = [f"Тест: {len(teH)} людських (4 домени), {len(teC)} Claude, {len(teM)} MamayLM.\n",
         "**A. Навчені на одному генераторі → тест на обох (AUROC)**\n",
         "| Детектор, навчання | → Claude | → MamayLM | MamayLM zero-shot | MamayLM few-shot | MamayLM, довжина ±15% |",
         "|---|---|---|---|---|---|"]
    for k, v in res["A"].items():
        L.append(f"| {k} | {f(v['vs_claude'])} | {f(v['vs_mamay'])} | {f(v['vs_mamay_zero_shot'])} | "
                 f"{f(v['vs_mamay_few_shot'])} | {f(v['vs_mamay_len_ok'])} |")
    L += ["\n**B. Готові / навчені на Claude детектори → MamayLM**\n",
          "| Детектор | AUROC → Claude | AUROC → MamayLM | recall Claude | recall MamayLM | FPR людей |",
          "|---|---|---|---|---|---|"]
    for k, v in res["B"].items():
        L.append(f"| {k} | {f(v['vs_claude'])} | {f(v['vs_mamay'])} | {v['recall_claude']:.2f} | "
                 f"{v['recall_mamay']:.2f} | {v['fpr_human']:.2f} |")
    (ROOT / "results" / "cross_generator_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
