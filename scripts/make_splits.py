"""Split raw human texts into Pool A (few-shot examples), Pool B (generation targets) and test.

- Grouped by doc_id: no source document appears in more than one pool (no leakage).
- Pool A: passages of 150-300 words, at most MAX_PER_DOC (default 1) per document.
- Pool B: passages of 150-500 words, at most MAX_PER_DOC per document; first PILOT_N (in file order) are the pilot.
- Test: everything from the remaining documents.
Fixed seed => reproducible.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "splits"
SEED = 42
POOL_A_N = 40
POOL_B_N = 150
PILOT_N = 10
DOMAINS = ["news", "fiction", "wikipedia", "court"]
# fiction has few distinct books -> allow 2 passages per book (book still belongs to one pool only)
MAX_PER_DOC = {"fiction": 2}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def dump(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def split_domain(domain):
    rows = load(RAW / f"{domain}.jsonl")
    rng = random.Random(f"{SEED}-{domain}")
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)
    docs = sorted(by_doc)
    rng.shuffle(docs)

    m = MAX_PER_DOC.get(domain, 1)
    pool_a, pool_b, used = [], [], set()
    # Pool A: one 150-300 word passage per document
    for d in docs:
        if len(pool_a) >= POOL_A_N:
            break
        cand = [r for r in by_doc[d] if 150 <= r["n_words"] <= 300]
        if cand:
            pool_a.extend(rng.sample(cand, min(m, len(cand), POOL_A_N - len(pool_a))))
            used.add(d)
    # Pool B: one 150-500 word passage per remaining document
    for d in docs:
        if len(pool_b) >= POOL_B_N:
            break
        if d in used:
            continue
        cand = [r for r in by_doc[d] if 150 <= r["n_words"] <= 500]
        if cand:
            pool_b.extend(rng.sample(cand, min(m, len(cand), POOL_B_N - len(pool_b))))
            used.add(d)
    test = [r for d in docs if d not in used for r in by_doc[d]]

    for i, r in enumerate(pool_b):
        r["pilot"] = i < PILOT_N
    dump(pool_a, OUT / f"{domain}_poolA.jsonl")
    dump(pool_b, OUT / f"{domain}_poolB.jsonl")
    dump(test, OUT / f"{domain}_test.jsonl")

    assert not ({r["doc_id"] for r in pool_a} & {r["doc_id"] for r in pool_b})
    assert not ({r["doc_id"] for r in pool_a + pool_b} & {r["doc_id"] for r in test})
    warn = "" if len(pool_a) == POOL_A_N and len(pool_b) == POOL_B_N else "  <-- short!"
    print(f"{domain:10s} A={len(pool_a):3d}  B={len(pool_b):3d}  test={len(test):4d}{warn}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for d in sys.argv[1:] or DOMAINS:
        split_domain(d)
