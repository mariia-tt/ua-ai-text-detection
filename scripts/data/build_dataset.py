"""Assemble the final dataset: human texts (Pool B targets that have AI pairs) + their AI pairs.

Output (data/final/):
  dataset.jsonl / dataset.csv  - paired human/AI texts (label: human|ai), pair_id = human target id
  human_test.jsonl             - held-out human texts (no overlap with Pool A/B)
  pool_A_examples.jsonl        - human few-shot examples (NOT for training/testing detectors)
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "data" / "final"
DOMAINS = ["news", "fiction", "wikipedia", "court"]
COLS = ["id", "pair_id", "label", "domain", "lang", "mode", "generator", "source", "date",
        "topic", "target_n_words", "n_words", "example_ids", "seed", "attempts", "flags",
        "pair_consistent", "topic_note", "text"]


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def dump(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ai = load(ROOT / "data" / "generated" / "ai_texts.jsonl")
    attempts = {}
    for p in (ROOT / "data" / "generated" / "raw").glob("*.jsonl"):
        for g in load(p):
            attempts[g["gen_id"]] = g.get("attempts")
    paired = {r["target_id"] for r in ai}
    # court topics: heuristic article sometimes contradicts the category -> zs/fs may diverge
    audit = {}
    ap = ROOT / "data" / "generated" / "court_topic_audit.jsonl"
    if ap.exists():
        audit = {a["target_id"]: a for a in load(ap)}

    def audit_fields(tid):
        a = audit.get(tid)
        if not a:
            return {"pair_consistent": None, "topic_note": None}
        note = None if a["topic_ok"] is not False else f"article mismatch; correct: {a['correct_article']}"
        return {"pair_consistent": a["pair_consistent"], "topic_note": note}
    topics = {r["target_id"]: r["topic"] for r in ai}

    rows, test, pool_a = [], [], []
    for d in DOMAINS:
        for h in load(SPLITS / f"{d}_poolB.jsonl"):
            if h["id"] in paired:
                rows.append({"id": h["id"], "pair_id": h["id"], "label": "human", "domain": d,
                             "lang": "uk", "mode": "human", "generator": None,
                             "source": h.get("source"), "date": h.get("date"),
                             "topic": topics[h["id"]], "target_n_words": None,
                             "n_words": h["n_words"], "example_ids": [], "seed": None,
                             "attempts": None, "flags": [], **audit_fields(h["id"]),
                             "text": h["text"]})
        test += load(SPLITS / f"{d}_test.jsonl")
        pool_a += load(SPLITS / f"{d}_poolA.jsonl")
    for r in ai:
        rows.append({"id": r["id"], "pair_id": r["target_id"], "label": "ai", "domain": r["domain"],
                     "lang": "uk", "mode": r["mode"], "generator": r["generator"],
                     "source": "generated", "date": None, "topic": r["topic"],
                     "target_n_words": r["target_n_words"], "n_words": r["n_words"],
                     "example_ids": r["example_ids"], "seed": r["seed"],
                     "attempts": r.get("attempts"), "flags": r["flags"],
                     **audit_fields(r["target_id"]), "text": r["text"]})
    rows.sort(key=lambda r: (r["domain"], r["pair_id"], r["mode"]))

    dump(rows, OUT / "dataset.jsonl")
    dump(test, OUT / "human_test.jsonl")
    dump(pool_a, OUT / "pool_A_examples.jsonl")
    with open(OUT / "dataset.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "example_ids": ";".join(r["example_ids"]), "flags": ";".join(r["flags"])})

    from collections import Counter
    c = Counter((r["domain"], r["mode"]) for r in rows)
    print(f"dataset: {len(rows)} rows")
    for k in sorted(c):
        print(f"  {k[0]:10s} {k[1]:9s} {c[k]}")
    print(f"human_test: {len(test)}   pool_A: {len(pool_a)}")


if __name__ == "__main__":
    main()
