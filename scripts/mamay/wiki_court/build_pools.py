"""Build pool_a.jsonl / pool_b.jsonl for wikipedia + court, the same way merge_splits.py did for news + fiction:
pool A = Masha's pool A, pool B = her 100 targets per domain with her exact prompts (same as Claude got)."""
import json
import sys
from pathlib import Path

DOMAINS = ["wikipedia", "court"]
data = Path(sys.argv[1])  # ua-ai-text-detection/data


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


chunks = {}
pool_a = []
for domain in DOMAINS:
    for split in ["poolA", "poolB", "test"]:
        for c in read_jsonl(data / "splits" / f"{domain}_{split}.jsonl"):
            chunks[c["id"]] = c
            if split == "poolA":
                pool_a.append({"id": c["id"], "domain": c["domain"], "text": c["text"],
                               "source": c["source"], "doc_id": c["doc_id"]})

prompts = {}
for domain in DOMAINS:
    for mode, short in [("zero_shot", "zero"), ("few_shot", "few")]:
        for p in read_jsonl(data / "prompts" / f"{domain}_{mode}.jsonl"):
            prompts[(p["target_id"], short)] = p

pool_b = []
for row in read_jsonl(data / "final" / "dataset.jsonl"):
    if row["label"] != "human" or row["domain"] not in DOMAINS:
        continue
    chunk = chunks[row["pair_id"]]
    assert chunk["text"] == row["text"], row["pair_id"]
    zero, few = prompts[(row["pair_id"], "zero")], prompts[(row["pair_id"], "few")]
    pool_b.append({
        "id": row["pair_id"], "domain": row["domain"], "text": chunk["text"], "source": chunk["source"],
        "doc_ids": [chunk["doc_id"]], "origin": "masha_dataset", "topic": zero["topic"],
        "prompts": {"zero": zero["prompt"], "few": few["prompt"]}, "few_example_ids": few["example_ids"],
    })

save_jsonl("pool_a.jsonl", pool_a)
save_jsonl("pool_b.jsonl", pool_b)
from collections import Counter
print("pool A:", Counter(r["domain"] for r in pool_a), "pool B:", Counter(r["domain"] for r in pool_b))
