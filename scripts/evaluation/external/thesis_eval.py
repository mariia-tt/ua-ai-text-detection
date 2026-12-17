"""Score thesis excerpts with a trained detector and its validation threshold."""
import argparse
import json
import math
from pathlib import Path

from scripts.data.external import ROOT, digest, thesis_rows, write_json

GPU_RESULTS = ROOT / "results/final_local/gpu"
ENCODERS = ("final_xlmr", "final_ukr_roberta", "final_mdeberta",
            "final_xlmr_multi", "final_ukr_roberta_multi", "final_mdeberta_multi")
TFIDF_MODEL = ROOT / "results/final_local/demo.joblib"


def score_encoder(args, rows, parser):
    name = args.encoder
    checkpoint = args.checkpoint or ROOT / "models" / f"{name}_best_trainable.pt"
    analysis = args.results / "analysis" / f"{name}_training.json"
    metrics = args.results / "metrics" / f"{name}.json"
    for path in (checkpoint, analysis, metrics):
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    training = json.loads(analysis.read_text(encoding="utf-8"))
    measured = json.loads(metrics.read_text(encoding="utf-8"))
    threshold = float(measured["threshold"])
    if (training["name"] != name or measured["detector"] != name or
            measured["threshold_source"] != "val_macro_f1" or not math.isfinite(threshold)):
        parser.error("Training log and metrics must match the encoder and provide a finite validation threshold")

    import torch
    from scripts.detectors.finetune_classifier import load_checkpoint, predict

    device = torch.device(training["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("This checkpoint was evaluated on CUDA. Run on the GPU host to match the validation score settings.")
    precision = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[training["args"]["precision"]]
    model, tokenizer = load_checkpoint(
        training["model"], checkpoint, device, require_all=training["args"]["train_emb"],
    )
    scored, _ = predict(
        model, rows, tokenizer, training["args"]["bs"], training["args"]["max_len"], device, precision=precision,
    )
    return {key: value["score"] for key, value in scored.items()}, threshold


def score_tfidf(checkpoint, rows):
    import joblib

    from .experiments import texts

    bundle = joblib.load(checkpoint)
    scores = bundle["model"].decision_function(texts(rows, bundle["masked"]))
    return {row["id"]: float(score) for row, score in zip(rows, scores)}, bundle["threshold"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--encoder", choices=("tfidf", *ENCODERS), required=True)
    parser.add_argument("--results", type=Path, default=GPU_RESULTS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error(f"Missing manifest: {args.manifest}")
    rows = thesis_rows(args.manifest)
    if not rows:
        parser.error("No thesis excerpts in the manifest")

    if args.encoder == "tfidf":
        checkpoint = args.checkpoint or TFIDF_MODEL
        if not checkpoint.is_file():
            parser.error(f"Missing local TF-IDF model: {checkpoint}")
        scored, threshold = score_tfidf(checkpoint, rows)
    else:
        scored, threshold = score_encoder(args, rows, parser)
    excerpts = [
        {"id": row["id"], "document_id": row["pair_id"], "source": row["source"],
         "provenance": row["provenance"], "n_words": row["n_words"], "text_sha256": digest(row["text"]),
         "score": scored[row["id"]], "above_threshold": scored[row["id"]] >= threshold}
        for row in rows
    ]
    if any(not math.isfinite(row["score"]) for row in excerpts):
        raise ValueError("Non-finite score in thesis results")
    by_provenance = {}
    for group in sorted({row["provenance"] for row in excerpts}):
        subset = [row for row in excerpts if row["provenance"] == group]
        flagged = sum(row["above_threshold"] for row in subset)
        summary = {"n": len(subset), "n_above_threshold": flagged, "above_threshold": flagged / len(subset)}
        if group == "verified_human":
            summary["fpr"] = summary["above_threshold"]
        by_provenance[group] = summary
    output = args.output or args.results / "theses" / f"{args.encoder}.json"
    write_json(output, {"encoder": args.encoder, "threshold_from_val": threshold,
                        "by_provenance": by_provenance, "excerpts": excerpts})
    print(output)


if __name__ == "__main__":
    main()
