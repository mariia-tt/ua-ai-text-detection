"""Export our MamayLM dataset in the same format as Masha's data/final/dataset.jsonl (not merged with hers).

Output (out/final/):
- dataset.jsonl / dataset.csv: human text + AI texts for every target that has at least one AI text

Fields as in Masha's dataset, plus:
- target_origin: masha_dataset (same human text, topic, N and examples as her Claude pairs) or danylo_old
- len_ok_15: AI length within ±15% of the human text (Masha's texts all are)
- mode_pair_ok: the target has both zero-shot and few-shot, so it can be used to compare modes
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

GENERATOR = "MamayLM-Gemma-3-27B-IT-v2.0 (lapathoniia API)"
MODE = {"zero": "zero_shot", "few": "few_shot"}
OUT = Path("out/final")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    targets = {row["id"]: row for row in read_jsonl("pool_b.jsonl")}
    generated = read_jsonl("out/generated.jsonl")
    attempts = Counter(row["id"] for row in read_jsonl("out/rejected.jsonl"))

    by_target = defaultdict(dict)
    for row in generated:
        by_target[row["target_id"]][row["mode"]] = row

    rows = []
    for target_id, modes in by_target.items():
        target = targets[target_id]
        human_words = len(target["text"].split())
        mode_pair_ok = len(modes) == 2
        rows.append({
            "id": target_id, "pair_id": target_id, "label": "human", "domain": target["domain"], "lang": "uk",
            "mode": "human", "generator": None, "source": target.get("source"), "doc_ids": target["doc_ids"],
            "target_origin": target["origin"], "topic": None, "target_n_words": None, "n_words": human_words,
            "example_ids": [], "seed": None, "temperature": None, "top_p": None, "attempts": None,
            "len_ok_15": None, "mode_pair_ok": mode_pair_ok, "rescued_from": None,
            "regen_failed": None, "text": target["text"],
        })
        for mode in ["zero", "few"]:
            if mode not in modes:
                continue
            g = modes[mode]
            rows.append({
                "id": f"{target_id}__{'zs' if mode == 'zero' else 'fs'}__mamay", "pair_id": target_id, "label": "ai",
                "domain": g["domain"], "lang": "uk", "mode": MODE[mode], "generator": GENERATOR,
                "source": "generated", "doc_ids": target["doc_ids"], "target_origin": target["origin"],
                "topic": g["topic"], "target_n_words": g["target_words"], "n_words": g["output_words"],
                "example_ids": g["example_ids"], "seed": g["seed"], "temperature": g["temperature"],
                "top_p": g["top_p"], "attempts": attempts[g["id"]] + 1,
                "len_ok_15": abs(g["output_words"] / g["target_words"] - 1) <= 0.15,
                "mode_pair_ok": mode_pair_ok, "rescued_from": g.get("rescued_from"),
                "regen_failed": g.get("regen_failed", False), "text": g["text"],
            })

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "dataset.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(OUT / "dataset.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in row.items()})

    print(f"{len(rows)} rows -> {OUT}/dataset.jsonl, dataset.csv")
    print(dict(sorted(Counter((r["domain"], r["mode"]) for r in rows).items())))
    ai = [r for r in rows if r["label"] == "ai"]
    print("AI within ±15%:", dict(Counter((r["domain"], r["mode"], r["len_ok_15"]) for r in ai)))


if __name__ == "__main__":
    main()
