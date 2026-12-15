"""Split generation prompts into per-item .txt files grouped into generation batches.

Each batch = one domain x one mode (zero-shot and few-shot are never generated in the same session).
Targets: first N_TARGETS of Pool B per domain (pilot targets excluded, they are already done),
plus a 'regen' batch for pilot texts whose first draft was extended instead of regenerated.

Output: data/batches/<batch_name>/NN_<gen_id>.txt  + data/batches/manifest.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "data" / "prompts"
SPLITS = ROOT / "data" / "splits"
RAW = ROOT / "data" / "generated" / "raw"
OUT = ROOT / "data" / "batches"
DOMAINS = ["news", "fiction", "wikipedia", "court"]
N_TARGETS = 100
BATCH = 15


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_batch(name, items, manifest):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(items):
        (d / f"{i:02d}_{r['gen_id']}.txt").write_text(
            f"gen_id: {r['gen_id']}\nlength_range: {r['length_range']}\n----- PROMPT -----\n{r['prompt']}\n",
            encoding="utf-8")
    manifest[name] = {"dir": str(d), "mode": items[0]["mode"], "n": len(items),
                      "out": str(RAW / f"{name}.jsonl")}


def main():
    manifest = {}
    for d in DOMAINS:
        targets = [r["id"] for r in load(SPLITS / f"{d}_poolB.jsonl")[:N_TARGETS] if not r.get("pilot")]
        for mode in ["zero_shot", "few_shot"]:
            prompts = {r["target_id"]: r for r in load(PROMPTS / f"{d}_{mode}.jsonl")}
            items = [prompts[t] for t in targets]
            for b in range(0, len(items), BATCH):
                write_batch(f"{d}_{mode}_b{b // BATCH:02d}", items[b:b + BATCH], manifest)
    # regenerate pilot texts that were extended rather than regenerated from scratch
    for d in ["news", "fiction"]:
        for mode in ["zero_shot", "few_shot"]:
            done = load(RAW / f"{d}_{mode}_pilot.jsonl")
            redo = {g["gen_id"] for g in done if (g.get("attempts") or 1) > 1}
            prompts = [r for r in load(PROMPTS / f"{d}_{mode}_pilot.jsonl") if r["gen_id"] in redo]
            if prompts:
                write_batch(f"{d}_{mode}_regen", prompts, manifest)
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(manifest), "batches,", sum(v["n"] for v in manifest.values()), "items")
    for k, v in manifest.items():
        print(f"  {k:28s} {v['n']}")


if __name__ == "__main__":
    main()
