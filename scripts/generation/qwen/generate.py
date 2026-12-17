"""Generate paired Ukrainian controls from the original prompts or Claude outputs."""
import argparse
import json
from collections import Counter
from pathlib import Path
import re

from scripts.data.external import LOCAL, PROMPTS, ROOT, SPLITS, benchmark_splits, digest, looks_ukrainian, read_jsonl, write_json
from .gen_checks import find_problems

DOMAINS = ("news", "fiction", "wikipedia", "court")


def tasks(args):
    base, pairs = benchmark_splits()
    chosen = set(args.splits)
    if args.mode == "paraphrase":
        for split in args.splits:
            for row in base[split]:
                if row["label"] == "ai" and row["mode"] == "zero_shot" and row["domain"] in args.domains:
                    target = row["n_words"]
                    prompt = (
                        f"Перефразуй цей текст українською приблизно у {target} слів. "
                        "Збережи жанр, факти та зміст, але зміни лексику і будову речень. "
                        "Поверни тільки перефразований текст.\n\n" + row["text"]
                    )
                    yield row["pair_id"], row["id"], row["domain"], split, "paraphrase", target, prompt
        return
    for domain in args.domains:
        for mode in ("zero_shot", "few_shot"):
            for row in read_jsonl(PROMPTS / f"{domain}_{mode}.jsonl"):
                pair = row["target_id"]
                if pairs.get(pair) in chosen:
                    yield pair, row["gen_id"], domain, pairs[pair], mode, row["target_n_words"], row["prompt"]


def load_local(model_name, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Install a CUDA-enabled PyTorch build or pass --device cpu.")
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()

    @torch.inference_mode()
    def generate(prompt, seed):
        torch.manual_seed(seed)
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        )
        encoded = tokenizer(formatted, return_tensors="pt").to(device)
        output = model.generate(**encoded, max_new_tokens=1024, do_sample=True, temperature=0.8, top_p=0.95)
        return tokenizer.decode(output[0, encoded.input_ids.shape[1]:], skip_special_tokens=True)

    return generate


def load_api(model_name):
    import os
    import requests

    import time

    url = os.environ.get("MAMAY_BASE_URL")
    # One key or several separated by commas: when a key runs out of credits, the next one is used.
    keys = [k.strip() for k in os.environ.get("MAMAY_API_KEY", "").split(",") if k.strip()]
    if not url or not keys:
        raise ValueError("Set MAMAY_BASE_URL (through /v1) and MAMAY_API_KEY in the environment")
    state = {"key": 0}

    def generate(prompt, seed):
        failures = 0
        while True:
            try:
                response = requests.post(
                    url.rstrip("/") + "/chat/completions",
                    headers={"Authorization": f"Bearer {keys[state['key']]}"},
                    json={"model": model_name, "messages": [{"role": "user", "content": prompt}],
                          "temperature": 0.8, "top_p": 0.95, "max_tokens": 1024, "seed": seed},
                    timeout=180,
                )
            except requests.RequestException as error:
                status, detail = None, str(error)
            else:
                if response.ok:
                    return response.json()["choices"][0]["message"]["content"]
                status, detail = response.status_code, response.text[:200]
            if status in (401, 402, 403, 429):
                print(f"Key {state['key'] + 1}/{len(keys)} refused ({status}): {detail}", flush=True)
                if state["key"] + 1 >= len(keys):
                    raise SystemExit("All API keys are exhausted. Rerun with new keys to continue.")
                state["key"] += 1
                continue
            failures += 1
            if failures > 5:
                raise SystemExit(f"API keeps failing ({status}): {detail}. Rerun the same command to resume.")
            print(f"API error ({status}), retry {failures}/5 in {10 * failures}s: {detail}", flush=True)
            time.sleep(10 * failures)

    return generate


def load_ollama(model_name, host="http://localhost:11434"):
    """Local model served by Ollama, same sampling as the other backends, thinking disabled."""
    import requests

    def generate(prompt, seed, max_tokens=1536):
        response = requests.post(f"{host}/api/chat", timeout=900, json={
            "model": model_name, "stream": False, "think": False,
            "messages": [{"role": "user", "content": prompt}],
            # 6144 fits the longest few-shot prompt (~3.5k tokens) plus the longest answer (490 words * 3 + 200)
            "options": {"temperature": 0.8, "top_p": 0.95, "seed": seed, "num_ctx": 6144,
                        "num_predict": max_tokens},
        })
        response.raise_for_status()
        return response.json()["message"]["content"]

    return generate


def run(args):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.tag):
        raise ValueError("Use letters, digits, dashes or underscores for --tag")
    config_file = args.output.with_suffix(args.output.suffix + ".config.json")
    config = {"model": args.model, "backend": args.backend, "tag": args.tag, "mode": args.mode,
              "checks": "scripts/generation/mamay/gen.py find_problems, length +-30%" if args.mode == "original" else "basic"}
    planned = []
    counts = Counter()
    for task in sorted(tasks(args), key=lambda task: (task[2], task[3], task[4], digest(task[1]))):
        group = task[2:5]
        if args.limit is None or counts[group] < args.limit:
            planned.append(task)
            counts[group] += 1
    if args.plan:
        print(json.dumps({"n": len(planned), "groups": {" / ".join(k): v for k, v in counts.items()}}, indent=2))
        return
    if not planned:
        raise ValueError("No tasks selected")
    if config_file.exists():
        if json.loads(config_file.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Pick a different output path. Existing configuration differs at {config_file}")
    elif args.output.exists() and args.output.stat().st_size:
        raise ValueError(f"Existing output is missing its configuration file: {config_file}")
    else:
        write_json(config_file, config)
    written = read_jsonl(args.output) if args.output.exists() else []
    done = {r["id"] for r in written}
    if len(done) != len(written):
        raise ValueError(f"Duplicate IDs in {args.output}")
    pending = [task for task in planned if f"{task[1]}__{args.tag}__{task[4]}" not in done]
    if not pending:
        print(f"All {len(planned)} selected rows already exist in {args.output}")
        return
    loaders = {"local": lambda: load_local(args.model, args.device), "api": lambda: load_api(args.model),
               "ollama": lambda: load_ollama(args.model)}
    generate = loaders[args.backend]()
    if args.mode == "original":
        # Same references as the MamayLM checks: the human target text and the few-shot examples
        prompt_rows = {r["gen_id"]: r for domain in DOMAINS for mode in ("zero_shot", "few_shot")
                       for r in read_jsonl(PROMPTS / f"{domain}_{mode}.jsonl")}
        base, _ = benchmark_splits()
        human_text = {r["pair_id"]: r["text"] for rows in base.values() for r in rows if r["label"] == "human"}
        examples = {r["id"]: r["text"] for r in read_jsonl(ROOT / "data/final/pool_A_examples.jsonl")}
    rejected_log = args.output.with_suffix(".rejected.jsonl")
    # Like scripts/generation/mamay/gen.py: a rerun continues the attempt numbers, so it tries new seeds
    last_attempt = Counter()
    for r in (read_jsonl(rejected_log) if rejected_log.exists() else []):
        last_attempt[r["id"]] = max(last_attempt[r["id"]], r["attempt"] + 1)
    rejected = 0
    with args.output.open("a", encoding="utf-8") as output, rejected_log.open("a", encoding="utf-8") as log:
        for index, (pair, source, domain, split, mode, target, prompt) in enumerate(pending, 1):
            row_id = f"{source}__{args.tag}__{mode}"
            seed = int(digest(row_id)[:8], 16)
            for attempt in range(last_attempt[row_id], last_attempt[row_id] + 3):
                if args.backend == "ollama":  # MamayLM budget: target words * 3 + 200 tokens
                    text = (generate(prompt, seed + attempt, max_tokens=target * 3 + 200) or "").strip()
                else:
                    text = (generate(prompt, seed + attempt) or "").strip()
                n = len(text.split())
                if args.mode == "original":
                    info = prompt_rows[source]
                    references = [human_text[pair]] + [examples[i] for i in info["example_ids"]]
                    problems = find_problems(text, target, references, info["topic"], 0.3)
                else:
                    problems = [] if (max(20, 0.7 * target) <= n <= 1.3 * target and looks_ukrainian(text)
                                      and digest(text) != digest(prompt.split("\n\n", 1)[1])) else ["basic check"]
                if not problems:
                    break
                log.write(json.dumps({"id": row_id, "attempt": attempt, "seed": seed + attempt,
                                      "problems": problems, "text": text}, ensure_ascii=False) + "\n")
                log.flush()
                print(f"Rejected {row_id} attempt {attempt}: {problems}", flush=True)
            else:
                rejected += 1
                print(f"Failed all 3 attempts: {row_id}", flush=True)
                continue
            row = dict(id=row_id, pair_id=pair, domain=domain, split=split, mode=mode, label="ai",
                       text=text, n_words=n, target_n_words=target, len_ok_15=abs(n - target) <= 0.15 * target,
                       generator=args.model, source_id=source, seed=seed + attempt)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(f"{index}/{len(pending)} {row_id}", flush=True)
    if rejected:
        raise SystemExit(f"{rejected} rows require review or generation with a different model. Partial output is available.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("local", "api", "ollama"), default="local")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--tag", default="qwen3b")
    parser.add_argument("--mode", choices=("original", "paraphrase"), default="original")
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=DOMAINS)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["test"])
    parser.add_argument("--limit", type=int, help="Rows per domain, split and mode")
    parser.add_argument("--output", type=Path, default=LOCAL / "qwen.jsonl")
    parser.add_argument("--plan", action="store_true", help="Count tasks without loading a model or calling the API")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
