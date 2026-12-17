"""Prepare blinded annotation sheets with calibration examples and score returned CSV responses."""
import argparse
import csv
from collections import defaultdict
import random
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

from scripts.evaluation.metrics import core
from scripts.data.external import LOCAL, benchmark_splits, checked_generated, read_csv, write_json


def sheet(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _select_calibration_examples(all_rows, rng, excluded_pairs):
    """Pick 1 human and 1 ai example per domain from non-test splits."""
    pool = [
        r for r in all_rows
        if r.get("split") != "test" and r["pair_id"] not in excluded_pairs
    ]
    # Fallback to any non-excluded rows if non-test splits are empty
    if not pool:
        pool = [r for r in all_rows if r["pair_id"] not in excluded_pairs]

    rng.shuffle(pool)
    by_domain_label = defaultdict(list)
    for row in pool:
        by_domain_label[(row["domain"], row["label"])].append(row)

    examples = []
    domains = sorted({r["domain"] for r in pool})
    for domain in domains:
        for label in ("human", "ai"):
            row = next(
                (r for r in by_domain_label[(domain, label)] if r["pair_id"] not in excluded_pairs),
                None,
            )
            if row:
                excluded_pairs.add(row["pair_id"])
                examples.append(row)
    return examples


def prepare(args):
    base, pairs = benchmark_splits()
   
    # Combine all splits first so we can pull calibration examples from train/dev
    all_base = [r for split_rows in base.values() for r in split_rows]
    gen_rows = list(checked_generated(args.generated, pairs))
    all_rows = all_base + gen_rows

    test_candidates = [r for r in all_rows if r.get("split") == "test"]

    # Allocate each pair at most once, so seeing one variant cannot reveal another.
    rng = random.Random(100)
    rng.shuffle(test_candidates)
    groups = defaultdict(list)
    for row in test_candidates:
        groups[(row["label"], row["domain"], row["mode"])].append(row)

    used, chosen = set(), []
    for _ in range(args.per_group):
        for group in sorted(groups):
            row = next((r for r in groups[group] if r["pair_id"] not in used), None)
            if row:
                used.add(row["pair_id"])
                chosen.append(row)
    rng.shuffle(chosen)

    # Select calibration examples (1 human + 1 ai per domain)
    examples = _select_calibration_examples(all_rows, rng, used) if args.examples else []

    public, key = [], []

    # 1. Prepend calibration examples with pre-filled labels
    for index, row in enumerate(examples, start=1):
        ex_id = f"example_{index:02d}"
        public.append(
            dict(
                item_id=ex_id,
                role=f"EXAMPLE ({row['domain']})",
                text=row["text"],
                guess=row["label"],
            )
        )

    # 2. Append blinded evaluation items
    for index, row in enumerate(chosen, start=1):
        blind_id = f"item_{index:03d}"
        public.append(
            dict(
                item_id=blind_id,
                role="EVALUATE",
                text=row["text"],
                guess="",
            )
        )
        key.append(
            dict(
                item_id=blind_id,
                id=row["id"],
                label=row["label"],
                domain=row["domain"],
                mode=row["mode"],
            )
        )

    args.directory.mkdir(parents=True, exist_ok=True)
    if any((args.directory / name).exists() for name in ("worksheet.csv", "answer_key.csv")):
        raise ValueError("Choose a new annotation directory to preserve existing ratings and answer key")

    sheet(args.directory / "worksheet.csv", ["item_id", "role", "text", "guess"], public)
    sheet(args.directory / "answer_key.csv", ["item_id", "id", "label", "domain", "mode"], key)
    print(
        f"{len(examples)} examples + {len(chosen)} evaluation items. "
        f"Give raters only worksheet.csv; fill human or ai in guess for EVALUATE rows."
    )


def evaluate(args):
    key_rows = read_csv(args.key, ("item_id", "label", "mode"))
    gold = {r["item_id"]: r for r in key_rows}
    outputs, ratings = {}, {}
    for file in args.responses:
        rows = read_csv(file, ("item_id", "guess"))
        # Ignore calibration example rows when scoring
        eval_rows = [r for r in rows if not r["item_id"].strip().startswith("example_")]
        guesses = {r["item_id"]: r["guess"].strip().lower() for r in eval_rows}

        if len(guesses) != len(eval_rows) or guesses.keys() != gold.keys() or set(guesses.values()) - {"ai", "human"}:
            raise ValueError(f"{file}: provide exactly one human/ai guess per item")

        name = str(file)
        ratings[name] = [int(guesses[item] == "ai") for item in gold]
        result = core([int(r["label"] == "ai") for r in key_rows], ratings[name], 0.5)
        result["accuracy"] = sum(guesses[item] == gold[item]["label"] for item in gold) / len(gold)
        result["recall_by_ai_mode"] = {
            mode: sum(guesses[item] == "ai" for item in items) / len(items)
            for mode in sorted({r["mode"] for r in key_rows if r["label"] == "ai"})
            for items in [[item for item, r in gold.items() if r["mode"] == mode and r["label"] == "ai"]]
        }
        outputs[name] = {k: result[k] for k in ("accuracy", "macro_f1", "fpr", "recall_ai", "recall_by_ai_mode")}

    agreements = []
    for index, (a, first) in enumerate(ratings.items()):
        for b, second in list(ratings.items())[index + 1:]:
            kappa = float(cohen_kappa_score(first, second)) if len(set(first + second)) > 1 else None
            agreements.append({"raters": [a, b], "kappa": kappa})
    write_json(args.output, {"n_items": len(gold), "raters": outputs, "agreement": agreements})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--directory", type=Path, default=LOCAL / "human_eval")
    prep.add_argument("--per-group", type=int, default=2)
    prep.add_argument("--generated", nargs="*", type=Path, default=[])
    prep.add_argument("--no-examples", dest="examples", action="store_false", help="Omit calibration examples")
    prep.set_defaults(action=prepare, examples=True)

    score = sub.add_parser("score")
    score.add_argument("--key", required=True, type=Path)
    score.add_argument("--output", required=True, type=Path)
    score.add_argument("responses", nargs="+", type=Path)
    score.set_defaults(action=evaluate)

    args = parser.parse_args()
    if hasattr(args, "per_group") and args.per_group < 1:
        parser.error("--per-group must be positive")
    args.action(args)


if __name__ == "__main__":
    main()