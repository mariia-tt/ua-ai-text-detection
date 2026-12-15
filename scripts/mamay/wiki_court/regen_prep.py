"""Length step, same as the news/fiction run (2026-11-22): texts shorter than 85% of the human text
go to out/replaced.jsonl (unchanged) and to out/rejected.jsonl (so new attempts get new seeds),
and are removed from out/generated.jsonl. Then regenerate them with --length-tolerance 0.15 and
run `restore` to put back originals where regeneration failed (regen_failed = true).

Also writes regen_zero.jsonl / regen_few.jsonl: pool B subsets with only the replaced targets, so the
regeneration does not also try targets that are still missing after the retries."""
import json
from pathlib import Path

REASON = "shorter than 85% (regenerated for ±15%)"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if Path("out/replaced.jsonl").exists():
    raise SystemExit("out/replaced.jsonl already exists: the length step was already prepared")

generated = read_jsonl("out/generated.jsonl")
short = [r for r in generated if r["output_words"] / r["target_words"] < 0.85]
keep = [r for r in generated if r["output_words"] / r["target_words"] >= 0.85]

append("out/replaced.jsonl", short)
append("out/rejected.jsonl", [r | {"problems": [REASON]} for r in short])
with open("out/generated.jsonl", "w", encoding="utf-8") as f:
    for row in keep:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

pool = read_jsonl("pool_b.jsonl")
for mode in ["zero", "few"]:
    ids = {r["target_id"] for r in short if r["mode"] == mode}
    with open(f"regen_{mode}.jsonl", "w", encoding="utf-8") as f:
        for row in pool:
            if row["id"] in ids:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{mode}: {len(ids)} texts to regenerate")
print(f"moved {len(short)} short texts, kept {len(keep)}")
