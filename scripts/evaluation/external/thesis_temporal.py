"""Compare equal-length thesis excerpts by year at fixed validation thresholds."""
import argparse
from collections import Counter
import math
from pathlib import Path

from scripts.data.external import LOCAL, ROOT, benchmark_splits, read_csv, thesis_rows, write_json
from .thesis_eval import ENCODERS, score_encoder

WORDS = 170


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=LOCAL / "lpnu_temporal/manifest.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--encoder", choices=ENCODERS, help="Use a trained GPU detector instead of TF-IDF")
    parser.add_argument("--results", type=Path, default=ROOT / "results/gpu")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    suffix = f"_{args.encoder}" if args.encoder else ""
    output = args.output or ROOT / "results/final_local" / f"lpnu_temporal{suffix}.json"
    manifest = read_csv(args.manifest, ("document_id", "specialty_code", "section"))
    specialties = {r["document_id"]: r["specialty_code"] for r in manifest}
    rows = {"2021": [], "2025": []}
    for row in thesis_rows(args.manifest):
        words = row["text"].split()
        if len(words) < WORDS or row["date"] not in rows:
            raise ValueError(f"Expected at least {WORDS} words and a study year for {row['id']}")
        specialty = specialties[row["pair_id"].removeprefix("thesis:")]
        rows[row["date"]].append(dict(row, text=" ".join(words[:WORDS]), n_words=WORDS, specialty_code=specialty))
    by_year = {year: Counter((r["specialty_code"], r["section"]) for r in subset) for year, subset in rows.items()}
    if not rows["2021"] or by_year["2021"] != by_year["2025"]:
        raise ValueError("Cohorts must have equal excerpt counts by specialty and section")
    documents = {year: Counter(r["pair_id"] for r in subset) for year, subset in rows.items()}
    if any(set(counts.values()) != {2} for counts in documents.values()):
        raise ValueError("Expected two usable excerpts per thesis")

    result = {
        "words_per_excerpt": WORDS,
        "documents_per_year": {year: len(counts) for year, counts in documents.items()},
        "specialty_sections": {"/".join(group): n for group, n in by_year["2021"].items()},
        "interpretation": "The proportion over the threshold on excerpts of unknown authorship provenance.",
    }
    if args.encoder:
        scores, threshold = score_encoder(args, rows["2021"] + rows["2025"], parser)
        if any(not math.isfinite(score) for score in scores.values()):
            raise ValueError("GPU model returned a non-finite score")
        result["encoder"] = args.encoder
        result["raw"] = {
            "threshold_from_val": threshold,
            "by_year": {year: summarize(subset, scores, threshold) for year, subset in rows.items()},
            "by_year_and_section": {
                year: {section: summarize([r for r in subset if r["section"] == section], scores, threshold)
                       for section in sorted({r["section"] for r in subset})}
                for year, subset in rows.items()
            },
        }
        write_json(output, result)
        print(output)
        return

    from .experiments import evaluate, fit, grouped

    base, _ = benchmark_splits()
    for setting, masked in (("raw", False), ("digit_masked", True)):
        bundle = fit(base["train"], base["val"], masked=masked)
        result[setting] = {"threshold_from_val": bundle["threshold"],
                           "by_year": {year: evaluate(bundle, subset) for year, subset in rows.items()},
                           "by_year_and_section": {
                               year: grouped(bundle, subset, lambda row: row["section"])
                               for year, subset in rows.items()
                           }}
    write_json(output, result)
    print(output)


def summarize(rows, scores, threshold):
    flagged = sum(scores[row["id"]] >= threshold for row in rows)
    return {"n": len(rows), "n_above_threshold": flagged, "above_threshold": flagged / len(rows)}


if __name__ == "__main__":
    main()
