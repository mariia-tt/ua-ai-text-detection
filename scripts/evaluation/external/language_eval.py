"""Compare ready-made detectors on EN and UK MULTITuDE news test excerpts."""
import argparse
from collections import defaultdict
from pathlib import Path

from scripts.evaluation.metrics import best_threshold, core
from scripts.data.external import ROOT, benchmark_splits, multitude_rows, write_json

MODELS = {
    "gpt2_en": ("openai-community/roberta-base-openai-detector", 0),
    "chatgpt_en": ("Hello-SimpleAI/chatgpt-detector-roberta", 1),
    "bibbbu_multilingual": ("bibbbu/multilingual-ai-human-detector_xlm-roberta-base", 1),
}


def match(rows, cap):
    strata = defaultdict(lambda: {"uk": [], "en": []})
    for row in rows:
        strata[row["generator"], min(row["n_words"] // 100, 5)][row["lang"]].append(row)
    selected = {"uk": [], "en": []}
    for group in strata.values():
        n = min(cap, len(group["uk"]), len(group["en"]))
        for lang, matches in selected.items():
            matches.extend(sorted(group[lang], key=lambda r: r["id"])[:n])
    if any(len({r["label"] for r in group}) < 2 for group in selected.values()):
        raise ValueError("MULTITuDE test needs EN and UK human and generated texts with common length support")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--model", choices=MODELS, default="gpt2_en")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cap", type=int, default=40, help="Maximum rows per language, generator and length bin")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    selected = match(multitude_rows(args.csv), args.cap)
    print({lang: len(rows) for lang, rows in selected.items()})
    if args.plan:
        return
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    model_id, ai_index = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).to(args.device).eval()

    @torch.inference_mode()
    def score(rows):
        scores = []
        for i in range(0, len(rows), 8):
            batch = tokenizer([r["text"] for r in rows[i:i + 8]], truncation=True, padding=True,
                              max_length=512, return_tensors="pt").to(args.device)
            scores.extend(model(**batch).logits.softmax(-1)[:, ai_index].cpu().tolist())
        return scores

    val = benchmark_splits()[0]["val"]
    threshold = best_threshold([int(r["label"] == "ai") for r in val], score(val))
    report = {"model": model_id, "threshold_from_uk_benchmark_val": threshold}
    for lang, rows in selected.items():
        report[lang] = core([int(r["label"] == "ai") for r in rows], score(rows), threshold)
    report["delta_auroc_uk_minus_en"] = report["uk"]["auroc"] - report["en"]["auroc"]
    path = args.output or ROOT / "results/final_local" / f"language_{args.model}.json"
    write_json(path, report)


if __name__ == "__main__":
    main()
