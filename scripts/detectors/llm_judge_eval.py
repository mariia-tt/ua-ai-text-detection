"""Convert LLM-judge outputs into prediction files and evaluate them with metrics.py.

Judge output: data/judge/out/<judge>_batch_XX.jsonl  {"jid","label","confidence","features",...}
score = P(AI) = confidence/100 if label == "ai" else 1 - confidence/100
Judges only scored the TEST split (blinded ids, see data/judge/key.json), so the threshold is the
fixed 0.5 (= the judge's own label).

Usage: python scripts/detectors/llm_judge_eval.py [judge ...]   (default: every judge found)
"""
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import metrics  # noqa: E402

KEY = json.loads((ROOT / "data" / "judge" / "key.json").read_text())


def main(judges):
    files = defaultdict(list)
    for p in glob.glob(str(ROOT / "data" / "judge" / "out" / "*_batch_*.jsonl")):
        files[Path(p).name.split("_batch_")[0]].append(p)
    gold = metrics.gold()
    for judge in judges or sorted(files):
        preds, feats = {}, Counter()
        for p in sorted(files[judge]):
            for l in open(p, encoding="utf-8"):
                if not l.strip():
                    continue
                r = json.loads(l)
                c = max(0, min(100, float(r["confidence"]))) / 100
                s = c if r["label"] == "ai" else 1 - c
                preds[KEY[r["jid"]]] = {"id": KEY[r["jid"]], "score": s, "prob": s,
                                        "label": r["label"], "features": r.get("features", [])}
        missing = [i for i in KEY.values() if i not in preds]
        print(f"{judge}: {len(preds)} judged, {len(missing)} missing")
        out = ROOT / "results" / "preds" / f"llmjudge_{judge}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for p in preds.values():
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        metrics.evaluate(out)
        # which features does the judge cite for texts it calls AI, split by true label
        by = defaultdict(Counter)
        for i, p in preds.items():
            if p["label"] == "ai":
                for ft in p["features"]:
                    by[gold[i]["label"]][ft.lower().strip(" .")] += 1
        an = ROOT / "results" / "analysis"
        an.mkdir(parents=True, exist_ok=True)
        (an / f"llmjudge_{judge}_features.json").write_text(
            json.dumps({k: v.most_common(40) for k, v in by.items()}, ensure_ascii=False, indent=1),
            encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
