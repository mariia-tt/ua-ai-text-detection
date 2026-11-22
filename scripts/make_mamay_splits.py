"""Put the MamayLM AI texts into the SAME detection split as their Claude counterparts (by pair_id).

in : data/mamay/dataset.jsonl (human rows duplicate data/final and are skipped),
     data/final/detection/{train,val,test}.jsonl
out: data/final/detection_mamay/{train,val,test}.jsonl  (MamayLM AI rows only, with `split`)
     data/final/dataset_multi.jsonl                       (Claude dataset + MamayLM AI rows, one table)
Humans are shared: evaluate MamayLM AI against the human rows of the same split in data/final/detection.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DET = ROOT / "data" / "final" / "detection"
OUT = ROOT / "data" / "final" / "detection_mamay"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    split = {}
    for s in ["train", "val", "test"]:
        for r in load(DET / f"{s}.jsonl"):
            split[r["pair_id"]] = s
    mam = [r for r in load(ROOT / "data" / "mamay" / "dataset.jsonl") if r["label"] == "ai"]
    OUT.mkdir(parents=True, exist_ok=True)
    by = {"train": [], "val": [], "test": []}
    for r in mam:
        r = dict(r, split=split[r["pair_id"]])
        by[r["split"]].append(r)
    for s, rows in by.items():
        with open(OUT / f"{s}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    claude = load(ROOT / "data" / "final" / "dataset.jsonl")
    with open(ROOT / "data" / "final" / "dataset_multi.jsonl", "w", encoding="utf-8") as f:
        for r in claude + mam:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print({s: len(v) for s, v in by.items()}, Counter((r["domain"], r["mode"]) for r in mam))
    print(f"dataset_multi: {len(claude) + len(mam)} rows")


if __name__ == "__main__":
    main()
