"""Compare Name That LLM originals and Ukrainian translations at one fixed threshold."""
import argparse
import math
import re
from collections import defaultdict
from pathlib import Path

from scripts.data.external import ROOT, digest, kaggle_rows, looks_ukrainian, read_jsonl, write_json, write_jsonl
from .thesis_eval import ENCODERS, GPU_RESULTS, score_encoder

TRANSLATOR = "facebook/nllb-200-3.3B"
TRANSLATION_CACHE = "nllb33_sent_uk"
# NLLB is trained on single sentences. Given several sentences at once it often translates only the
# first one and stops: chunks of 3 sentences left 41 of 180 texts under 60% of the English word count,
# one sentence at a time left none. Cross-sentence context (pronoun gender) is the price.
CHUNK_SENTENCES = 1
CHUNK_TOKENS = 160
SOURCE_LIMIT = 256
# Split after . ! ? or … (plus closing quotes/brackets) when the next sentence starts with a capital or digit
SENTENCE_END = re.compile(r"(?<=[.!?\u2026])[\"'\u201d\u2019)\]]*\s+(?=[\"'\u201c\u2018(\[]?[A-Z0-9])")


def sentences(paragraph):
    return [part.strip() for part in SENTENCE_END.split(paragraph) if part.strip()]


def chunks(paragraph, count_tokens):
    """Greedily group consecutive sentences, at most CHUNK_SENTENCES and CHUNK_TOKENS per chunk."""
    grouped, current, size = [], [], 0
    for sentence in sentences(paragraph):
        n = count_tokens(sentence)
        if current and (len(current) == CHUNK_SENTENCES or size + n > CHUNK_TOKENS):
            grouped.append(" ".join(current))
            current, size = [], 0
        current.append(sentence)
        size += n
    if current:
        grouped.append(" ".join(current))
    return grouped


def select(rows, prompt_count):
    groups = defaultdict(list)
    generators = {row["generator"] for row in rows}
    for row in rows:
        groups[row["pair_id"]].append(row)
    complete = [
        pair for pair, group in groups.items()
        if len(group) == len(generators) and {row["generator"] for row in group} == generators
    ]
    if len(complete) < prompt_count:
        raise ValueError(f"Requested {prompt_count} complete prompts, found {len(complete)}")
    selected = sorted(complete, key=digest)[:prompt_count]
    return [row for pair in selected for row in sorted(groups[pair], key=lambda row: row["generator"])]


def translate(rows, partial, reuse=()):
    """Translate rows, appending each result to `partial` so an interrupted run resumes where it stopped.
    Rows already translated in `reuse` (same translator, other sample sizes) are taken from there."""
    import json

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    done = {}
    for path in [*reuse, partial]:
        if path.is_file():
            done.update({r["id"]: r for r in read_jsonl(path)})
    wanted = {row["id"]: digest(row["text"]) for row in rows}
    done = {key: r for key, r in done.items() if wanted.get(key) == r["source_hash"]}
    if done:
        print(f"Reusing {len(done)} existing translations", flush=True)
    pending = [row for row in rows if row["id"] not in done]
    if pending:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the translation stage")
        tokenizer = AutoTokenizer.from_pretrained(TRANSLATOR, src_lang="eng_Latn")
        # 3.3B in FP16 needs ~6.2 GiB; small batches keep the peak under 8 GB
        model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATOR, dtype=torch.float16).to("cuda").eval()
        target = tokenizer.convert_tokens_to_ids("ukr_Cyrl")
        count = lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])
        partial.parent.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode(), partial.open("a", encoding="utf-8") as out:
            for row in pending:
                paragraphs, truncated, at_limit = [], False, False
                for paragraph in row["text"].split("\n"):
                    parts, translated = chunks(paragraph, count), []
                    for start in range(0, len(parts), 4):
                        batch = parts[start:start + 4]
                        truncated |= any(len(ids) > SOURCE_LIMIT for ids in tokenizer(batch)["input_ids"])
                        tokens = tokenizer(batch, padding=True, truncation=True, max_length=SOURCE_LIMIT,
                                           return_tensors="pt").to("cuda")
                        limit = int(tokens["input_ids"].shape[1] * 2.5) + 20
                        # no_repeat_ngram_size stops the rare "word word word ..." loops of beam search
                        output = model.generate(**tokens, forced_bos_token_id=target, num_beams=4,
                                                max_new_tokens=limit, no_repeat_ngram_size=4)
                        at_limit |= any(int((ids != tokenizer.pad_token_id).sum()) >= limit + 1 for ids in output)
                        translated += [t.strip() for t in tokenizer.batch_decode(output, skip_special_tokens=True)]
                        del tokens, output
                        torch.cuda.empty_cache()
                    paragraphs.append(" ".join(translated))
                text = "\n".join(paragraphs).strip()
                if not text:
                    raise ValueError(f"Empty translation for {row['id']}")
                record = {
                    "id": row["id"], "source_hash": digest(row["text"]), "text": text,
                    "looks_ukrainian": looks_ukrainian(text), "source_truncated": truncated,
                    "hit_generation_limit": at_limit, "length_ratio": len(text.split()) / row["n_words"],
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                done[row["id"]] = record
                print(f"Translated {len(done)}/{len(rows)}", flush=True)
    for row in rows:
        if done[row["id"]]["source_hash"] != digest(row["text"]):
            raise ValueError(f"Partial translation for {row['id']} does not match the CSV")
    return [done[row["id"]] for row in rows]


def report(rows, originals, translated, threshold):
    groups = defaultdict(list)
    for row in rows:
        groups[row["generator"]].append(row["id"])

    def metrics(ids):
        en = sum(originals[row_id] >= threshold for row_id in ids)
        uk = sum(translated[row_id] >= threshold for row_id in ids)
        return {"n": len(ids), "detected_en": en, "detected_uk_translation": uk,
                "recall_en": en / len(ids), "recall_uk_translation": uk / len(ids)}

    return {"overall": metrics([row["id"] for row in rows]),
            "by_generator": {key: metrics(ids) for key, ids in sorted(groups.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--prompts", type=int, default=10)
    parser.add_argument("--encoder", choices=ENCODERS, default="final_mdeberta")
    parser.add_argument("--results", type=Path, default=GPU_RESULTS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/final_local/kaggle_pair")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.prompts < 1:
        parser.error("--prompts must be positive")
    originals = select(kaggle_rows(args.csv), args.prompts)
    print(f"{len(originals)} rows, {args.prompts} paired prompts, {len({r['generator'] for r in originals})} generators",
          flush=True)
    if args.plan:
        return

    cache = args.output / f"{TRANSLATION_CACHE}_{args.prompts}_prompts.jsonl"
    if cache.is_file():
        translations = read_jsonl(cache)
        if [(r["id"], r["source_hash"]) for r in translations] != [
                (r["id"], digest(r["text"])) for r in originals]:
            parser.error(f"Cached translations at {cache} do not match this CSV and sample")
    else:
        partial = cache.with_suffix(".partial.jsonl")
        reuse = [path for path in sorted(args.output.glob(f"{TRANSLATION_CACHE}_*_prompts*.jsonl"))
                 if path not in (cache, partial)]
        translations = translate(originals, partial, reuse)
        write_jsonl(cache, translations)
        partial.unlink()

    translated = [dict(row, id=row["id"] + ":uk", text=tr["text"], n_words=len(tr["text"].split()))
                  for row, tr in zip(originals, translations)]
    scores, threshold = score_encoder(args, originals + translated, parser)
    if any(not math.isfinite(value) for value in scores.values()):
        raise ValueError("Found non-finite detector scores")
    uk_scores = {en["id"]: scores[uk["id"]] for en, uk in zip(originals, translated)}
    result = report(originals, scores, uk_scores, threshold)
    result.update(encoder=args.encoder, translator=TRANSLATOR,
                  translation_unit="one sentence at a time",
                  threshold_from_val=threshold,
                  n_prompts=args.prompts, prompt_ids=sorted({r["pair_id"] for r in originals}),
                  n_translation_language_check_failed=sum(not r["looks_ukrainian"] for r in translations),
                  n_translation_sources_truncated=sum(r["source_truncated"] for r in translations),
                  n_translation_at_generation_limit=sum(r["hit_generation_limit"] for r in translations),
                  n_translation_under_60pct_words=sum(r["length_ratio"] < 0.6 for r in translations))
    path = args.output / f"{args.encoder}_{args.prompts}_prompts.json"
    write_json(path, result)
    print(path)


if __name__ == "__main__":
    main()
