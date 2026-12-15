"""Train/val/test split for detector experiments.

Grouped by pair_id: a human text and its two AI versions always land in the same split
(otherwise the detector could match topics across splits). Stratified by domain, fixed seed.
60/20/20 of the 100 pairs per domain.

Output: data/final/detection/{train,val,test}.jsonl  (rows from dataset.jsonl + "split")
Extra:  data/final/detection/human_extra.jsonl = human_test.jsonl (human-only, for FPR by domain)
"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "data" / "final"
OUT = FINAL / "detection"
SEED = 42
FRAC = {"train": 0.6, "val": 0.2, "test": 0.2}


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def dump(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load(FINAL / "dataset.jsonl")
    pairs_by_domain = defaultdict(set)
    for r in rows:
        pairs_by_domain[r["domain"]].add(r["pair_id"])
    assign = {}
    for d, pairs in pairs_by_domain.items():
        pairs = sorted(pairs)
        random.Random(f"{SEED}-{d}").shuffle(pairs)
        n = len(pairs)
        a, b = round(n * FRAC["train"]), round(n * (FRAC["train"] + FRAC["val"]))
        for i, p in enumerate(pairs):
            assign[p] = "train" if i < a else "val" if i < b else "test"
    out = defaultdict(list)
    for r in rows:
        r["split"] = assign[r["pair_id"]]
        out[r["split"]].append(r)
    for s, rs in out.items():
        dump(rs, OUT / f"{s}.jsonl")
        ai = sum(r["label"] == "ai" for r in rs)
        print(f"{s:5s} n={len(rs):4d} human={len(rs) - ai:3d} ai={ai:3d}")
    extra = load(FINAL / "human_test.jsonl")
    for r in extra:
        r.update({"label": "human", "mode": "human", "split": "human_extra"})
    dump(extra, OUT / "human_extra.jsonl")
    print(f"human_extra n={len(extra)}")


if __name__ == "__main__":
    main()
