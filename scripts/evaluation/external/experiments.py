"""Train the demo detector and evaluate fixed-threshold robustness."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from scripts.evaluation.metrics import best_threshold, bootstrap, core
from scripts.data.external import (
    DETECTION, ROOT, SPLITS, benchmark_splits, checked_generated, digest, kaggle_rows,
    read_jsonl, thesis_rows, write_json,
)

OUTPUT = ROOT / "results/final_local"
NUMBERS = re.compile(r"\d", re.UNICODE)
MAMAY = ROOT / "data/final/detection_mamay"


def labels(rows):
    return np.array([int(row["label"] == "ai") for row in rows])


def texts(rows, masked=False):
    return [NUMBERS.sub("0", row["text"]) if masked else row["text"] for row in rows]


def fit(train, val, masked=False):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True,
                        max_features=200_000, min_df=2, lowercase=False),
        LogisticRegression(C=30, class_weight="balanced", max_iter=5000, random_state=42),
    )
    model.fit(texts(train, masked), labels(train))
    return {"model": model, "threshold": best_threshold(labels(val), model.decision_function(texts(val, masked))),
            "masked": masked}


def evaluate(bundle, rows, ci=False):
    if not rows:
        raise ValueError("Cannot evaluate an empty subset")
    scores = bundle["model"].decision_function(texts(rows, bundle["masked"]))
    threshold = bundle["threshold"]
    positive = scores >= threshold
    y = labels(rows)
    result = {"n": len(rows), "n_above_threshold": int(positive.sum()), "above_threshold": float(positive.mean())}
    if y.sum() == len(y):
        result["recall_ai"] = result["above_threshold"]
    elif all(row["label"] == "human" for row in rows):
        result["fpr"] = result["above_threshold"]
    elif all(row["label"] in {"human", "ai"} for row in rows):
        result.update(core(y, scores, threshold))
        if ci:
            result["ci95"] = bootstrap(rows, dict(zip((r["id"] for r in rows), scores)), threshold)
    return result


def grouped(bundle, rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return {key: evaluate(bundle, values) for key, values in sorted(groups.items())}


def temporal(bundle, old, modern):
    historical = defaultdict(list)
    recent = defaultdict(list)
    for row in old:
        historical[row["domain"]].append(row)
    for row in modern:
        recent[row["domain"]].append(row)
    out = {}
    for domain in sorted(historical.keys() & recent.keys()):
        # Compare only strata with common length support, with equal counts in each era.
        selected = [[], []]
        for bucket in (1, 2, 3, 4, 5):
            groups = [
                sorted((r for r in rows if min(r["n_words"] // 100, 5) == bucket),
                       key=lambda r: digest(r["id"]))
                for rows in (historical[domain], recent[domain])
            ]
            limit = min(map(len, groups))
            for result, group in zip(selected, groups):
                result.extend(group[:limit])
        if selected[0]:
            out[domain] = {"through_2021": evaluate(bundle, selected[0]),
                           "from_2023": evaluate(bundle, selected[1])}
    return out


def run(args):
    base, pairs = benchmark_splits()
    bundle = fit(base["train"], base["val"])
    masked = fit(base["train"], base["val"], masked=True)
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output / "demo.joblib")
    report = {
        "threshold_from_val": bundle["threshold"],
        "benchmark": evaluate(bundle, base["test"], ci=True),
        "digit_masked_benchmark": evaluate(masked, base["test"], ci=True),
    }
    mamay = list(checked_generated([MAMAY / f"{s}.jsonl" for s in SPLITS], pairs))
    supplied = list(checked_generated(args.generated, pairs))
    all_generated = mamay + supplied
    if len({r["id"] for r in all_generated}) != len(all_generated):
        raise ValueError("Generated rows collide with one another")
    if {r["id"] for r in all_generated} & {r["id"] for rows in base.values() for r in rows}:
        raise ValueError("Generated ids collide with the benchmark")
    humans = {r["pair_id"]: r for r in base["test"] if r["label"] == "human"}
    cross = defaultdict(list)
    original_ai = {(r["pair_id"], r["mode"]): r for r in base["test"] if r["label"] == "ai"}
    diverse_train = base["train"] + [r for r in all_generated if r["split"] == "train" and "mamay" in r["generator"].lower()]
    diverse = fit(diverse_train, base["val"])
    for row in all_generated:
        if row["split"] == "test" and row["pair_id"] in humans:
            cross[(row["generator"], row["domain"], row["mode"])].append(row)
    report["generator_and_mode"] = {}
    for (generator, domain, mode), ai in sorted(cross.items()):
        matched_humans = [humans[pair] for pair in sorted({r["pair_id"] for r in ai})]
        compare_mode = "zero_shot" if mode == "paraphrase" else mode
        claude = [original_ai[(r["pair_id"], compare_mode)] for r in ai
                  if (r["pair_id"], compare_mode) in original_ai]
        result = {"claude_train": evaluate(bundle, matched_humans + ai),
                  "claude_mamay_train": evaluate(diverse, matched_humans + ai)}
        if len(claude) == len(ai):
            result["matched_claude_reference"] = evaluate(bundle, matched_humans + claude)
        if mode == "paraphrase":
            result["paired_recall_delta_vs_original"] = (
                result["claude_train"]["recall_ai"] - result["matched_claude_reference"]["recall_ai"]
            )
        report["generator_and_mode"][" / ".join((generator, domain, mode))] = result
    report["leave_one_domain_out_tfidf"] = {}
    for domain in sorted({r["domain"] for r in base["test"]}):
        lodo = fit(*[[r for r in base[s] if r["domain"] != domain] for s in ("train", "val")])
        report["leave_one_domain_out_tfidf"][domain] = evaluate(lodo, [r for r in base["test"] if r["domain"] == domain])

    outside_human = read_jsonl(DETECTION / "human_extra.jsonl")
    if args.kaggle:
        kaggle = kaggle_rows(args.kaggle)
        if not kaggle:
            raise ValueError("Name That LLM train.csv is empty")
        kaggle_scores = bundle["model"].decision_function(texts(kaggle))
        short, long = min(r["n_words"] for r in kaggle), max(r["n_words"] for r in kaggle)
        overlapping_ua = [r for r in base["test"] if short <= r["n_words"] <= long]
        report["name_that_llm"] = {"overall": evaluate(bundle, kaggle),
                                  "by_generator": grouped(bundle, kaggle, lambda r: r["generator"]),
                                  "n_prompts": len({r["pair_id"] for r in kaggle}),
                                  "word_range": [short, long],
                                  "score_range": [float(kaggle_scores.min()), float(kaggle_scores.max())],
                                  "uk_test_in_overlapping_word_range": evaluate(bundle, overlapping_ua)
                                  if overlapping_ua else None}
    if args.theses:
        theses = thesis_rows(args.theses)
        report["lpnu_theses"] = {
            "excerpt_scores": [
                {"id": r["id"], "document_id": r["pair_id"], "year": r["date"], "source": r["source"],
                 "provenance": r["provenance"], "n_words": r["n_words"], "score": float(score),
                 "above_threshold": bool(score >= bundle["threshold"])}
                for r, score in zip(theses, bundle["model"].decision_function(texts(theses)))
            ] if theses else [],
            "by_provenance": grouped(bundle, theses, lambda r: r["provenance"]),
            "by_year_and_provenance": grouped(bundle, theses, lambda r: f'{r["date"]} / {r["provenance"]}'),
        }
        outside_human += [r for r in theses if r["label"] == "human"]
    if args.modern:
        modern_rows = read_jsonl(args.modern)
        if any(r["label"] != "human" or int(r["date"][:4]) < 2023 for r in modern_rows):
            raise ValueError("Modern controls must be verified human texts dated 2023 or later")
        outside_human += modern_rows
    excluded = {digest(r["text"]) for rows in base.values() for r in rows}
    historical, recent = [], []
    for row in outside_human:
        date = str(row.get("date") or "")
        fingerprint = digest(row["text"])
        if not re.match(r"^\d{4}", date) or fingerprint in excluded:
            continue
        excluded.add(fingerprint)
        year = int(date[:4])
        if year <= 2021:
            historical.append(row)
        elif year >= 2023:
            recent.append(row)
    report["h4_temporal"] = {
        "domain_and_length_matched": {
            "raw": temporal(bundle, historical, recent), "digit_masked": temporal(masked, historical, recent),
        },
        "recent_human_by_domain": grouped(bundle, recent, lambda r: r["domain"]),
        "historical_human_by_domain": grouped(bundle, historical, lambda r: r["domain"]),
    }
    write_json(args.output / "experiments.json", report)
    print(f"Benchmark AUROC {report['benchmark']['auroc']:.3f}, macro-F1 {report['benchmark']['macro_f1']:.3f}")
    print(args.output / "experiments.json")


def demo(args):
    bundle = joblib.load(args.model)
    sources = [(str(path), path.read_text(encoding="utf-8")) for path in args.files]
    if not sources:
        examples = benchmark_splits()[0]["test"]
        sources = [(f"benchmark / {label}", next(r["text"] for r in examples if r["label"] == label))
                   for label in ("human", "ai")]
    for name, text in sources:
        if not text.strip():
            raise ValueError(f"Empty text: {name}")
        score = float(bundle["model"].decision_function([text])[0])
        prediction = "AI" if score >= bundle["threshold"] else "людина"
        print(f"{name} | бал {score:+.3f} | поріг {bundle['threshold']:+.3f} | клас {prediction}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    exp = sub.add_parser("run")
    exp.add_argument("--output", type=Path, default=OUTPUT)
    exp.add_argument("--kaggle", type=Path, help="Labeled Name That LLM train.csv")
    exp.add_argument("--theses", type=Path, help="Reviewed thesis excerpt manifest CSV")
    exp.add_argument("--modern", type=Path, help="Verified 2023+ Ukrainian controls in benchmark JSONL schema")
    exp.add_argument("--generated", type=Path, nargs="*", default=[])
    exp.set_defaults(action=run)
    predict = sub.add_parser("demo")
    predict.add_argument("--model", type=Path, default=OUTPUT / "demo.joblib")
    predict.add_argument("files", type=Path, nargs="*")
    predict.set_defaults(action=demo)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
