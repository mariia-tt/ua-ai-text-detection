"""Off-the-shelf HF AI-text classifiers, applied zero-shot (no fine-tuning) to the Ukrainian data.

score = prob = softmax(logits)[ai_index]   (higher = more AI)

Usage: python -I scripts/detectors/hf_classifier.py --model <hf_id> --name hf_<short> --ai-index 1 [--max-len 512]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MAX_TOKENS, PREDS, load_rows, pick_device, write_items  # noqa: E402

from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

SANITY = [  # (expected, text) tiny English sanity probe for the label mapping (not part of evaluation)
    ("human", "lol idk, i just left it overnight and it kinda worked?? no clue why tbh"),
    ("ai", "There are several important factors to consider when addressing this question. "
           "First, it is essential to understand the underlying context. Additionally, it is "
           "worth noting that various perspectives exist. In conclusion, a balanced approach is recommended."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ai-index", type=int, required=True)
    ap.add_argument("--max-len", type=int, default=MAX_TOKENS)
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()

    dev = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(dev).eval()
    print("id2label:", model.config.id2label, "ai_index:", args.ai_index)

    @torch.no_grad()
    def probs(texts):
        enc = tok(texts, return_tensors="pt", truncation=True, max_length=args.max_len, padding=True).to(dev)
        return torch.softmax(model(**enc).logits.float(), -1)[:, args.ai_index].cpu().tolist()

    print("sanity:", [(e, round(p, 3)) for (e, _), p in zip(SANITY, probs([t for _, t in SANITY]))])

    rows = load_rows()
    t0 = time.time()
    out = []
    for i in range(0, len(rows), args.bs):
        b = rows[i:i + args.bs]
        for r, p in zip(b, probs([r["text"] for r in b])):
            out.append({"id": r["id"], "score": p, "prob": p})
    dt = time.time() - t0
    write_items(args.name, out)
    meta = {"model": args.model, "ai_index": args.ai_index, "id2label": model.config.id2label,
            "max_len": args.max_len, "device": dev, "n": len(out), "runtime_s": round(dt, 1)}
    raw = PREDS.parent / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / f"{args.name}.meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main()
