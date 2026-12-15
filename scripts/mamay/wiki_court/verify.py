"""Sanity checks for the wikipedia + court MamayLM run (run from project/wiki_court after generation)."""
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
import sys

sys.path.insert(0, "..")
from gen import COURT_HEADER  # noqa: E402


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


pool = {r["id"]: r for r in read_jsonl("pool_b.jsonl")}
gen = read_jsonl("out/generated.jsonl")
rej = read_jsonl("out/rejected.jsonl")
problems = []

# one accepted text per (target, mode), none for unknown targets
ids = Counter(r["id"] for r in gen)
problems += [f"duplicate accepted: {i}" for i, n in ids.items() if n > 1]
problems += [f"unknown target: {r['target_id']}" for r in gen if r["target_id"] not in pool]

for r in gen:
    t = pool[r["target_id"]]
    if r["prompt_hash"] != hashlib.md5(t["prompts"][r["mode"]].encode()).hexdigest():
        problems.append(f"prompt differs from Claude's: {r['id']}")
    if r["mode"] == "few" and r["example_ids"] != t["few_example_ids"]:
        problems.append(f"few-shot examples differ: {r['id']}")
    if r["target_words"] != len(t["text"].split()):
        problems.append(f"target length mismatch: {r['id']}")
    text = r["text"]
    if COURT_HEADER.search(text):
        problems.append(f"court header kept: {r['id']}")
    if re.search(r"[ыэъё]", text, re.I):
        problems.append(f"russian letters: {r['id']}")
    if not 0.7 <= r["output_words"] / r["target_words"] <= 1.3:
        problems.append(f"length outside ±30%: {r['id']}")
    if r["model_id"] != "MamayLM-Gemma-3-27B-IT-v2.0" or r["temperature"] != 0.8 or r["top_p"] != 0.95:
        problems.append(f"generation settings differ: {r['id']}")

# identical outputs across targets would mean something is cached or broken
texts = Counter(r["text"] for r in gen)
problems += [f"identical text used {n}x" for n in texts.values() if n > 1]

print("PROBLEMS:", len(problems))
for p in problems[:30]:
    print("  ", p)

print("\naccepted / missing per domain and mode (100 targets each):")
done = {(r["target_id"], r["mode"]) for r in gen}
for domain in ["wikipedia", "court"]:
    for mode in ["zero", "few"]:
        rows = [r for r in gen if r["domain"] == domain and r["mode"] == mode]
        ratios = [r["output_words"] / r["target_words"] for r in rows]
        missing = [t for t in pool if pool[t]["domain"] == domain and (t, mode) not in done]
        in15 = sum(abs(x - 1) <= 0.15 for x in ratios)
        med = statistics.median(ratios) if ratios else float("nan")
        print(f"  {domain:9} {mode:4}: {len(rows):3} ok, {len(missing):3} missing, "
              f"len ratio median {med:.2f}, within ±15%: {in15}/{len(rows)}")
        if missing:
            print("      missing:", missing[:15], "..." if len(missing) > 15 else "")

reasons = defaultdict(Counter)
for r in rej:
    for p in r["problems"]:
        reasons[(r["domain"], r["mode"])][re.sub(r"\d+/\d+", "", p).strip()] += 1
print("\nrejection reasons (all attempts):")
for k, c in sorted(reasons.items()):
    print("  ", " ".join(k), dict(c))
