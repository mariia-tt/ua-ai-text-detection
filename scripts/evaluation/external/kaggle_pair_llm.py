"""Same paired Name That LLM sample as kaggle_pair, but translated by a local LLM through Ollama.

The translator is itself an LLM, so these translations are an LLM rewrite into Ukrainian,
not a neutral machine translation: report them next to the NLLB results, not instead of them.
"""
import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

from scripts.data.external import ROOT, digest, kaggle_rows, looks_ukrainian, read_jsonl, write_json
from .kaggle_pair import report, select
from .thesis_eval import ENCODERS, GPU_RESULTS, score_encoder

SYSTEM = (
    "You are a professional English-to-Ukrainian translator. Translate the user's text into Ukrainian "
    "faithfully and completely: keep every sentence, the paragraph breaks, lists and formatting. "
    "Do not summarise, shorten, explain, comment or add anything. Output only the Ukrainian translation."
)


def ollama_translate(text, args):
    body = json.dumps({
        "model": args.model, "stream": False, "think": False,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        "options": {"num_ctx": args.num_ctx, "num_predict": args.num_predict, "temperature": 0, "seed": 0},
    }).encode()
    request = urllib.request.Request(f"{args.host}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        answer = json.load(response)
    return answer["message"]["content"].strip(), answer.get("done_reason"), answer.get("eval_count", 0)


def translate(rows, cache, args):
    done = {r["id"]: r for r in read_jsonl(cache)} if cache.is_file() else {}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("a", encoding="utf-8") as out:
        for i, row in enumerate(rows, 1):
            if row["id"] in done:
                if done[row["id"]]["source_hash"] != digest(row["text"]):
                    raise ValueError(f"Cached translation for {row['id']} does not match the CSV")
                continue
            start = time.time()
            text, reason, n_tokens = ollama_translate(row["text"], args)
            if not text:
                raise ValueError(f"Empty translation for {row['id']}")
            record = {"id": row["id"], "source_hash": digest(row["text"]), "text": text,
                      "looks_ukrainian": looks_ukrainian(text), "hit_generation_limit": reason == "length",
                      "output_tokens": n_tokens}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            done[row["id"]] = record
            print(f"Translated {i}/{len(rows)} ({n_tokens} tok, {time.time() - start:.0f}s)", flush=True)
    return [done[row["id"]] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--prompts", type=int, default=10)
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=1536)
    parser.add_argument("--encoders", nargs="+", choices=ENCODERS, default=list(ENCODERS))
    parser.add_argument("--results", type=Path, default=GPU_RESULTS)
    parser.add_argument("--output", type=Path, default=ROOT / "results/final_local/kaggle_pair")
    parser.add_argument("--translate-only", action="store_true")
    args = parser.parse_args()

    originals = select(kaggle_rows(args.csv), args.prompts)
    tag = args.model.replace(":", "_").replace(".", "")
    cache = args.output / f"{tag}_uk_{args.prompts}_prompts.jsonl"
    translations = translate(originals, cache, args)
    print(f"{cache}: {sum(not r['looks_ukrainian'] for r in translations)} not Ukrainian, "
          f"{sum(r['hit_generation_limit'] for r in translations)} at generation limit", flush=True)
    if args.translate_only:
        return
    unload = json.dumps({"model": args.model, "keep_alive": 0}).encode()
    try:  # free the GPU: Ollama otherwise keeps the translator loaded and the encoders run out of memory
        urllib.request.urlopen(urllib.request.Request(f"{args.host}/api/generate", unload,
                                                      {"Content-Type": "application/json"}), timeout=60).read()
        time.sleep(3)
    except OSError:
        pass

    translated = [dict(row, id=row["id"] + ":uk", text=tr["text"], n_words=len(tr["text"].split()))
                  for row, tr in zip(originals, translations)]
    for encoder in args.encoders:
        enc_args = argparse.Namespace(encoder=encoder, results=args.results, checkpoint=None)
        scores, threshold = score_encoder(enc_args, originals + translated, parser)
        if any(not math.isfinite(value) for value in scores.values()):
            raise ValueError("Found non-finite detector scores")
        uk_scores = {en["id"]: scores[uk["id"]] for en, uk in zip(originals, translated)}
        result = report(originals, scores, uk_scores, threshold)
        result.update(encoder=encoder, translator=f"ollama:{args.model}", num_ctx=args.num_ctx,
                      threshold_from_val=threshold, n_prompts=args.prompts,
                      prompt_ids=sorted({r["pair_id"] for r in originals}),
                      n_translation_language_check_failed=sum(not r["looks_ukrainian"] for r in translations),
                      n_translation_at_generation_limit=sum(r["hit_generation_limit"] for r in translations))
        path = args.output / f"{tag}_{encoder}_{args.prompts}_prompts.json"
        write_json(path, result)
        print(path, result["overall"], flush=True)


if __name__ == "__main__":
    main()
