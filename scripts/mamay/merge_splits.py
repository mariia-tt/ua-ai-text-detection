"""Switch our pools to Masha's splits, so both datasets (Claude + MamayLM) share one split.

What it does:
- pool_a.jsonl  = Masha's pool A (news, fiction): the same few-shot examples Claude saw.
- pool_b.jsonl  = 1) Masha's 100 targets per domain from data/final/dataset.jsonl, with her exact
                     prompts (same topic, N and examples), so MamayLM and Claude pairs differ only
                     by the generator;
                  2) our old targets that are safe to keep (their document is not in Masha's pool A
                     and is not the document of one of her targets).
- out/generated.jsonl keeps only zero-shot texts of kept old targets. Everything else (old few-shot
  texts, texts for dropped targets) moves to out/excluded.jsonl with a reason.
- out/human_test_exclude.json: ids from Masha's human_test.jsonl that must be removed from the human
  test set, because the same document is a target here (it has an AI pair).

Old files are copied to backup_<time>/ first. Run once: uv run merge_splits.py
"""
import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DOMAINS = ["news", "fiction"]
SPLITS = ["poolA", "poolB", "test"]
OUR_SOURCE = {"nashi_groshi": "ner-uk/ng", "bruk": "ner-uk/bruk"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def letters(text):
    return re.sub(r"[^а-яіїєґ]", "", text.lower())


class DocIndex:
    """Finds which of Masha's documents a text comes from (texts are cut differently, so we
    compare 120-letter pieces of letters-only text)."""

    def __init__(self, chunks):
        self.chunks = [(c["doc_id"], letters(c["text"])) for c in chunks]

    def docs_of(self, text):
        mine = letters(text)
        my_piece = mine[len(mine) // 2:len(mine) // 2 + 120]
        found = set()
        for doc_id, theirs in self.chunks:
            middle = theirs[len(theirs) // 2:len(theirs) // 2 + 120]
            if middle in mine or theirs[:120] in mine or my_piece in theirs:
                found.add(doc_id)
        return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masha", default="дата-nlp-20261121T101525Z-1-001/дата-nlp/data")
    args = parser.parse_args()
    masha = Path(args.masha)

    old_pool_b = read_jsonl("pool_b.jsonl")
    if any("origin" in row for row in old_pool_b):
        raise SystemExit("pool_b.jsonl is already merged. Restore it from backup_*/ to run again.")

    backup = Path(f"backup_{datetime.now():%Y%m%d_%H%M%S}")
    backup.mkdir()
    for path in ["pool_a.jsonl", "pool_b.jsonl", "out"]:
        if Path(path).is_dir():
            shutil.copytree(path, backup / path)
        elif Path(path).exists():
            shutil.copy(path, backup / path)
    print(f"Backup: {backup}/")

    # Masha's splits (split is by document, no document is in two splits)
    chunks = []
    for domain in DOMAINS:
        for split in SPLITS:
            for row in read_jsonl(masha / "splits" / f"{domain}_{split}.jsonl"):
                chunks.append(row | {"split": split})
    doc_split = {c["doc_id"]: c["split"] for c in chunks}
    chunk_by_id = {c["id"]: c for c in chunks}
    index = DocIndex(chunks)

    # 1. pool A = Masha's pool A, same order as her files (example sampling depends on order)
    pool_a = [
        {"id": c["id"], "domain": c["domain"], "text": c["text"], "source": c["source"], "doc_id": c["doc_id"]}
        for c in chunks if c["split"] == "poolA"
    ]

    # 2. Masha's targets with her exact prompts
    dataset = read_jsonl(masha / "final" / "dataset.jsonl")
    prompts = {}
    for domain in DOMAINS:
        for mode, short in [("zero_shot", "zero"), ("few_shot", "few")]:
            for p in read_jsonl(masha / "prompts" / f"{domain}_{mode}.jsonl"):
                prompts[(p["target_id"], short)] = p
    new_targets = []
    for row in dataset:
        if row["label"] != "human" or row["domain"] not in DOMAINS:
            continue
        chunk = chunk_by_id[row["pair_id"]]
        zero, few = prompts[(row["pair_id"], "zero")], prompts[(row["pair_id"], "few")]
        new_targets.append({
            "id": row["pair_id"],
            "domain": row["domain"],
            "text": chunk["text"],
            "source": chunk["source"],
            "doc_ids": [chunk["doc_id"]],
            "origin": "masha_dataset",
            "topic": zero["topic"],
            "prompts": {"zero": zero["prompt"], "few": few["prompt"]},
            "few_example_ids": few["example_ids"],
        })
    target_docs = {doc for t in new_targets for doc in t["doc_ids"]}

    # 3. our old targets
    kept, dropped = [], {}
    test_exclude = set()
    for row in old_pool_b:
        docs = index.docs_of(row["text"])
        splits = {doc_split[d] for d in docs}
        if "poolA" in splits:
            dropped[row["id"]] = "document is in Masha's pool A (few-shot examples)"
            continue
        if docs & target_docs:
            dropped[row["id"]] = "same document as Masha's target (her target is used instead)"
            continue
        if "test" in splits:
            test_exclude |= {c["id"] for c in chunks if c["doc_id"] in docs and c["split"] == "test"}
        own_doc = f"ner:{row['ner_id']}" if row.get("ner_id") else row["id"]
        kept.append(row | {
            "source": OUR_SOURCE.get(row.get("source"), row.get("source")),
            "doc_ids": sorted(docs) or [own_doc],
            "masha_splits": sorted(splits),
            "origin": "danylo_old",
        })

    # Masha's targets first: `--limit` and interrupted runs cover the shared targets first
    pool_b = new_targets + kept
    save_jsonl("pool_a.jsonl", pool_a)
    save_jsonl("pool_b.jsonl", pool_b)

    # 4. generated texts: keep zero-shot of kept old targets, the rest goes to excluded
    kept_ids = {row["id"] for row in kept}
    good, excluded = [], []
    for row in read_jsonl("out/generated.jsonl"):
        if row["target_id"] in dropped:
            excluded.append(row | {"excluded": dropped[row["target_id"]]})
        elif row["mode"] == "few":
            excluded.append(row | {"excluded": "few-shot with old pool A examples (they are in Masha's dataset/test)"})
        elif row["target_id"] in kept_ids:
            good.append(row)
        else:
            excluded.append(row | {"excluded": "target not in pool B"})
    save_jsonl("out/generated.jsonl", good)
    with open("out/excluded.jsonl", "a", encoding="utf-8") as f:
        for row in excluded:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open("out/human_test_exclude.json", "w", encoding="utf-8") as f:
        json.dump(sorted(test_exclude), f, ensure_ascii=False, indent=1)

    # report
    print("pool A:", dict(Counter(r["domain"] for r in pool_a)))
    print("pool B:", dict(Counter((r["domain"], r["origin"]) for r in pool_b)))
    print("dropped old targets:", dict(Counter(dropped.values())))
    print("generated kept:", dict(Counter((r["domain"], r["mode"]) for r in good)))
    print("generated excluded:", dict(Counter(r["excluded"] for r in excluded)))
    print(f"Masha's human_test ids to remove: {len(test_exclude)} -> out/human_test_exclude.json")
    todo = defaultdict(int)
    done = {r["id"] for r in good}
    for t in pool_b:
        for mode in ["zero", "few"]:
            if not any(d.startswith(f"{t['id']}|{mode}|") for d in done):
                todo[t["domain"]] += 1
    print("texts left to generate:", dict(todo))


if __name__ == "__main__":
    main()
