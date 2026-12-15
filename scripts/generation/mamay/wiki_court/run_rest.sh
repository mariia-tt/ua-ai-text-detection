#!/bin/bash
# Remaining generation, cheapest and highest-yield first. Every missing text gets at most 6 attempts in total.
# Run from project/wiki_court. Each step prints a header to out/run_rest.log.
set -u
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
GEN="uv run --project .. ../gen.py"
MODEL="MamayLM-Gemma-3-27B-IT-v2.0"

# pool B subset: targets whose text for MODE is missing and has used exactly USED attempts
subset() {  # domain mode used out
python3 - "$@" <<'EOF'
import json, sys, collections
domain, mode, used, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
done = {json.loads(l)["id"] for l in open("out/generated.jsonl")}
last = collections.defaultdict(int)
for l in open("out/rejected.jsonl"):
    r = json.loads(l); last[r["id"]] = max(last[r["id"]], r["attempt"])
n = 0
with open(out, "w", encoding="utf-8") as f:
    for l in open("pool_b.jsonl"):
        t = json.loads(l)
        gid = f"{t['id']}|{mode}|MamayLM-Gemma-3-27B-IT-v2.0"
        if t["domain"] == domain and gid not in done and last[gid] == used:
            f.write(l); n += 1
print(n)
EOF
}

retry() {  # domain mode used
    local file="retry_$1_$2_$3.jsonl"
    local n; n=$(subset "$1" "$2" "$3" "$file")
    echo "=== retry $1 $2 (used $3 attempts): $n texts, $((6 - $3)) more attempts each"
    [ "$n" -gt 0 ] && $GEN generate --modes "$2" --pool-b "$file" --attempts $((6 - $3))
}

# 1. cheap retries: wikipedia and court few-shot (3 of 6 attempts used)
retry wikipedia zero 3
retry wikipedia few 3
retry court few 3

# 2. length step, same as the news/fiction run
echo "=== length step"
python3 regen_prep.py
for mode in zero few; do
    [ -s "regen_$mode.jsonl" ] && $GEN generate --modes $mode --pool-b "regen_$mode.jsonl" --length-tolerance 0.15
done
$GEN restore

# 3. court zero-shot retries last (8% success per call): whatever budget is left
for used in 1 2 3 4 5; do retry court zero $used; done
echo "=== ALL DONE"
