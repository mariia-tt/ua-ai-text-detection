"""Put the MamayLM AI texts into the SAME detection split as their Claude counterparts (by pair_id).

in : data/mamay/dataset.jsonl (human rows duplicate data/final and are skipped),
     data/final/detection/{train,val,test}.jsonl
out: data/final/detection_mamay/{train,val,test}.jsonl  (MamayLM AI rows only, with `split`)
     data/final/detection_multi/{train,val,test}.jsonl  (Claude split + MamayLM AI rows of the same pairs)
     data/final/dataset_multi.jsonl                       (Claude dataset + MamayLM AI rows, one table)
Humans are shared: evaluate MamayLM AI against the human rows of the same split in data/final/detection.
detection_multi is the training set for "Claude + MamayLM" models (DETECTION_DIR=data/final/detection_multi).
The Claude split itself is fixed and never changed here.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DET = ROOT / "data" / "final" / "detection"
OUT = ROOT / "data" / "final" / "detection_mamay"
MULTI = ROOT / "data" / "final" / "detection_multi"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def save(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    split, base = {}, {}
    for s in ["train", "val", "test"]:
        base[s] = load(DET / f"{s}.jsonl")
        for r in base[s]:
            split[r["pair_id"]] = s
    mam = [r for r in load(ROOT / "data" / "mamay" / "dataset.jsonl") if r["label"] == "ai"]
    OUT.mkdir(parents=True, exist_ok=True)
    by = {"train": [], "val": [], "test": []}
    for r in mam:
        r = dict(r, split=split[r["pair_id"]])
        by[r["split"]].append(r)
    MULTI.mkdir(parents=True, exist_ok=True)
    for s, rows in by.items():
        save(OUT / f"{s}.jsonl", rows)
        save(MULTI / f"{s}.jsonl", base[s] + rows)
    claude = load(ROOT / "data" / "final" / "dataset.jsonl")
    save(ROOT / "data" / "final" / "dataset_multi.jsonl", claude + mam)
    print({s: len(v) for s, v in by.items()}, Counter((r["domain"], r["mode"]) for r in mam))
    print(f"dataset_multi: {len(claude) + len(mam)} rows")
    print("detection_multi:", {s: Counter(r["label"] for r in base[s] + by[s]) for s in by})


if __name__ == "__main__":
    main()
