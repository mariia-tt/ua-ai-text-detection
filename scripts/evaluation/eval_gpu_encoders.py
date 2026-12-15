"""GPU encoders and TF-IDF (eval_tfidf_generators) trained on Claude vs Claude + MamayLM: the same human test texts against each generator.

Human side: 80 test humans. AI side: Claude test (160), MamayLM test (148), Qwen (157, seen by no model).
Threshold: macro-F1 on the val split each model was trained with. Extra false alarms: 1163 human_extra texts.
TPR@1%FPR (Claude texts): threshold on 1243 human texts (test + human_extra).

    python -m scripts.evaluation.eval_gpu_encoders [--preds results/gpu/preds]

Needs <name>.jsonl and <name>_qwen.jsonl, plus <name>_mamay.jsonl for the Claude-only models.
Writes results/gpu/cross_generator.json and results/gpu/cross_generator.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from scripts.evaluation.metrics import best_threshold, load

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "data" / "final"
OUT = ROOT / "results" / "gpu"
MODELS = {"tfidf": "TF-IDF + LogReg", "final_mdeberta": "mDeBERTa-v3", "final_ukr_roberta": "ukr-roberta",
          "final_xlmr": "XLM-R"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", type=Path, default=OUT / "preds")
    a = ap.parse_args()
    test = load(FINAL / "detection_multi" / "test.jsonl")
    human = [r for r in test if r["label"] == "human"]
    extra = load(FINAL / "detection" / "human_extra.jsonl")
    ai = {"claude": [r for r in test if (r.get("generator") or "").startswith("claude")],
          "mamay": [r for r in test if (r.get("generator") or "").startswith("Mamay")],
          "qwen": load(ROOT / "data" / "qwen" / "generated.jsonl")}
    res = {}
    for enc, title in MODELS.items():
        for suffix, trained, split in (("", "Claude", "detection"), ("_multi", "Claude + MamayLM", "detection_multi")):
            name = enc + suffix
            s = {}
            for part in ("", "_mamay", "_qwen"):
                p = a.preds / f"{name}{part}.jsonl"
                if p.exists():
                    s.update({r["id"]: float(r["score"]) for r in load(p)})
            get = lambda rows: np.array([s[r["id"]] for r in rows])
            val = load(FINAL / split / "val.jsonl")
            t = best_threshold(np.array([r["label"] == "ai" for r in val], int), get(val))
            h, pool = get(human), np.concatenate([get(human), get(extra)])
            out = {"encoder": title, "train": trained, "threshold": t, "fpr_test": float(np.mean(h >= t)),
                   "fpr_human_extra": float(np.mean(get(extra) >= t)),
                   "tpr@1fpr_claude": float(np.mean(get(ai["claude"]) > np.quantile(pool, 0.99, method="higher")))}
            for g, rows in ai.items():
                z = np.concatenate([h, get(rows)])
                y = np.r_[np.zeros(len(h), int), np.ones(len(rows), int)]
                out[g] = {"n": len(rows), "auroc": float(roc_auc_score(y, z)),
                          "macro_f1": float(f1_score(y, (z >= t).astype(int), average="macro")),
                          "recall": float(np.mean(get(rows) >= t))}
            res[name] = out
    L = [f"Тест: {len(human)} людських текстів проти {len(ai['claude'])} Claude, {len(ai['mamay'])} MamayLM, "
         f"{len(ai['qwen'])} Qwen. У клітинках генераторів: AUROC / recall AI. Qwen не бачила жодна модель.\n",
         "| Модель | Навчання | Claude | MamayLM | Qwen | FPR (80 test) | FPR (1163 human_extra) | TPR@1%FPR, Claude |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res.values():
        cells = " | ".join(f"{r[g]['auroc']:.3f} / {r[g]['recall']:.2f}" for g in ai)
        L.append(f"| {r['encoder']} | {r['train']} | {cells} | {r['fpr_test']:.3f} | {r['fpr_human_extra']:.3f} | "
                 f"{r['tpr@1fpr_claude']:.2f} |")
    (OUT / "cross_generator.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (OUT / "cross_generator.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
