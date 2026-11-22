"""Join raw generator outputs with prompt metadata, validate, and write the final AI dataset.

Raw outputs: data/generated/raw/*.jsonl  with {"gen_id", "text", "generator"}
Prompts:     data/prompts/*.jsonl        (from build_prompts.py)
Output:      data/generated/ai_texts.jsonl  (+ report printed)

Checks: length within ±15% of the human target, markdown/heading/list artefacts,
meta-commentary ("ось текст", "згенерован"), Latin/Russian letters.
"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "data" / "prompts"
RAW = ROOT / "data" / "generated" / "raw"
OUT = ROOT / "data" / "generated" / "ai_texts.jsonl"

META_RE = re.compile(r"(ось (мій |ваш )?текст|згенерован|як мовна модель|сподіваюся|^звісно)", re.I | re.M)
MD_RE = re.compile(r"(^#{1,6}\s|^\s*[-*•]\s|\*\*|^\s*\d+[.)]\s)", re.M)
RU_RE = re.compile(r"[ыэъё]", re.I)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    prompts = {}
    for p in glob.glob(str(PROMPTS / "*.jsonl")):
        for r in load(p):
            prompts[r["gen_id"]] = r
    # regen files are applied last so they override earlier versions of the same gen_id
    files = sorted(glob.glob(str(RAW / "*.jsonl")), key=lambda p: ("_regen" in p, p))
    latest = {}
    for p in files:
        for g in load(p):
            latest[g["gen_id"]] = (g, p)
    rows, stats = [], defaultdict(lambda: defaultdict(int))
    for g, p in latest.values():
        if True:
            meta = prompts.get(g["gen_id"])
            if meta is None:
                print("unknown gen_id", g["gen_id"], "in", p)
                continue
            text = g["text"].strip()
            n = len(text.split())
            lo, hi = meta["length_range"]
            flags = []
            if not lo <= n <= hi:
                flags.append("length")
            if MD_RE.search(text):
                flags.append("markdown")
            if META_RE.search(text):
                flags.append("meta")
            if RU_RE.search(text):
                flags.append("ru_letters")
            rec = {k: v for k, v in meta.items() if k != "prompt"}
            rec.update({"id": g["gen_id"], "label": "ai", "generator": g.get("generator"),
                        "attempts": g.get("attempts"), "raw_file": Path(p).name,
                        "prompt": meta["prompt"], "text": text, "n_words": n,
                        "len_ratio": round(n / meta["target_n_words"], 3), "flags": flags})
            rows.append(rec)
            key = (meta["domain"], meta["mode"])
            stats[key]["n"] += 1
            for fl in flags:
                stats[key][fl] += 1
    rows.sort(key=lambda r: r["id"])
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} -> {OUT}")
    for (d, m), s in sorted(stats.items()):
        ratios = sorted(r["len_ratio"] for r in rows if r["domain"] == d and r["mode"] == m)
        med = ratios[len(ratios) // 2]
        print(f"{d:10s} {m:9s} n={s['n']:3d} len_out={s['length']:2d} md={s['markdown']:2d} "
              f"meta={s['meta']:2d} ru={s['ru_letters']:2d} median_len_ratio={med}")


if __name__ == "__main__":
    main()
