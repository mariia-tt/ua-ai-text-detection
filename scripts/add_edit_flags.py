"""Mark AI texts that a generating agent may have hand-edited after generation.

Source: the agents' own hand-back reports during generation (2026-11-21). They named the batches, not
always the individual texts, so the flag is set for every text of a reported batch ("possibly").
This is a lower bound: an agent that edited without saying so is not covered.

  court_zero_shot_pilot     "in three texts I fixed wording" (named 000445, 000334)
  fiction_zero_shot_b03     "fixed a few typos by hand-editing the saved drafts"
  fiction_zero_shot_regen   typo fixes: "від малку" -> "змалку", "повзучи" -> "поповзаючи"
  wikipedia_zero_shot_b01   "slight grammatical touch-ups after generation"
  wikipedia_few_shot_b02    one Russian word, one mixed-script word, several names

Adds `possibly_edited` (bool) and `edit_batch` (str|None) to every row of the final data files.
Idempotent. Usage: .venv/bin/python -I scripts/add_edit_flags.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITED_BATCHES = ["court_zero_shot_pilot", "fiction_zero_shot_b03", "fiction_zero_shot_regen",
                  "wikipedia_zero_shot_b01", "wikipedia_few_shot_b02"]
JSONL = ["data/generated/ai_texts.jsonl", "data/final/dataset.jsonl", "data/final/dataset_multi.jsonl",
         "data/final/detection/train.jsonl", "data/final/detection/val.jsonl", "data/final/detection/test.jsonl"]
CSV = ["data/final/dataset.csv"]


def edited_map():
    m = {}
    for l in open(ROOT / "data/generated/ai_texts.jsonl", encoding="utf-8"):
        r = json.loads(l)
        b = Path(r["raw_file"]).stem
        if b in EDITED_BATCHES:
            m[r["id"]] = b
    return m


def main():
    m = edited_map()
    for rel in JSONL:
        p = ROOT / rel
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        for r in rows:
            r["possibly_edited"] = r["id"] in m
            r["edit_batch"] = m.get(r["id"])
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{rel}: {sum(r['possibly_edited'] for r in rows)} / {len(rows)} flagged")
    for rel in CSV:
        p = ROOT / rel
        with open(p, encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            rows, cols = list(rd), list(rd.fieldnames)
        for c in ["possibly_edited", "edit_batch"]:
            if c not in cols:
                cols.insert(cols.index("text") if "text" in cols else len(cols), c)
        for r in rows:
            r["possibly_edited"] = str(r["id"] in m)
            r["edit_batch"] = m.get(r["id"], "")
        with open(p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"{rel}: {sum(r['possibly_edited'] == 'True' for r in rows)} / {len(rows)} flagged")


if __name__ == "__main__":
    main()
