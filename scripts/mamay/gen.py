# /// script
# requires-python = ">=3.10"
# dependencies = ["openai", "python-dotenv"]
# ///
import argparse
import hashlib
import json
import os
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import APIStatusError, OpenAI

from prompts import COURT_NOTE, EXAMPLE, FEW_SHOT, GENRES, TOPIC_PROMPT, ZERO_SHOT

OUT_DIR = Path("out")
TOPICS_FILE = OUT_DIR / "topics.jsonl"
GENERATED_FILE = OUT_DIR / "generated.jsonl"
REJECTED_FILE = OUT_DIR / "rejected.jsonl"
EXCLUDED_FILE = OUT_DIR / "excluded.jsonl"  # texts removed by merge_splits.py


# ---------- files ----------

def read_jsonl(path):
    if not Path(path).exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # half-written last line if the script was killed
    return rows


def append_jsonl(path, row):
    OUT_DIR.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_targets(path, limit):
    """Texts from pool B, first `limit` per domain (all if limit is None)."""
    if not Path(path).exists():
        raise SystemExit(f"File not found: {path}")
    per_domain = defaultdict(int)
    targets = []
    for row in read_jsonl(path):
        if limit is None or per_domain[row["domain"]] < limit:
            targets.append(row)
            per_domain[row["domain"]] += 1
    return targets


# ---------- model ----------

class ApiKeys:
    """Several API keys (one per team member). When a key runs out of credits, we move to the next one."""

    def __init__(self, keys, base_url):
        self.clients = [OpenAI(api_key=key, base_url=base_url, max_retries=5, timeout=300) for key in keys]
        self.current = 0

    def client(self):
        return self.clients[self.current]

    def next_key(self):
        if self.current + 1 >= len(self.clients):
            return False
        self.current += 1
        print(f"Switching to API key #{self.current + 1} of {len(self.clients)}")
        return True


def ask_model(keys, model, prompt, temperature, top_p, max_tokens, seed=None):
    while True:
        try:
            response = keys.client().chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                seed=seed,
            )
            break
        except APIStatusError as e:
            # 401/402/403/429 usually mean this key has no credits left or is limited
            if e.status_code in (401, 402, 403, 429) and keys.next_key():
                continue
            raise
    text = response.choices[0].message.content or ""
    tokens = response.usage.total_tokens if response.usage else 0
    return text.strip(), tokens


# ---------- prompts ----------

def count_words(text):
    return len(text.split())


def choose_examples(pool, target, k, seed):
    # same rule as Masha's build_prompts.py: random from the whole domain pool A, seed "42-<target id>"
    if len(pool) < k:
        raise SystemExit(f"Not enough examples in pool A for domain {target['domain']}")
    rng = random.Random(f"{seed}-{target['id']}")  # fixed, but different for each target
    return rng.sample(pool, k)


def build_prompt(domain, topic, n_words, examples):
    genre, genre_acc = GENRES[domain]
    if not examples:
        return ZERO_SHOT.format(genre=genre_acc, topic=topic, n=n_words)
    blocks = [EXAMPLE.format(i=i, text=ex["text"]) for i, ex in enumerate(examples, start=1)]
    return FEW_SHOT.format(genre=genre, examples="\n\n".join(blocks), topic=topic, n=n_words)


# ---------- checks ----------

META_PHRASES = re.compile(r"^\s*(ось|звісно|звичайно|безумовно|гаразд)\b.{0,60}[:!]|сподіваюся,|згенерован", re.I | re.M)
MARKDOWN = re.compile(r"^\s*(#|\*\s|•)|\*\*", re.M)
# Parts of a full court decision that the human fragments never contain (0 of 100 human, 0 of 200 Claude
# court texts; 0 hits in all news/fiction data). MamayLM zero-shot often writes them, and the `title` check
# misses spaced-out capitals ("У Х В А Л А") and "ВСТАНОВИВ:" in the middle of the text. Added 2026-12-15.
COURT_HEADER = re.compile(
    r"^\s*(?:[А-ЯІЇЄҐ]\s){3,}[А-ЯІЇЄҐ]"
    r"|ІМЕНЕМ\s+УКРАЇНИ|Іменем\s+України"
    r"|^\s*(?:УХВАЛА|РІШЕННЯ|ПОСТАНОВА|ВИРОК|Ухвала суду|Вирок|Рішення)\s*$"
    r"|^\s*Справа\s*№"
    r"|ВСТАНОВИ(?:В|ЛА|Л)\s*:", re.M)


def shingles(text, n=8):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def topic_names(topic):
    """Capitalized words that are not at the start of a sentence (people, companies, places).
    We keep only the beginning of each word, so different cases still match (Архипа -> архи)."""
    names = set()
    for sentence in re.split(r"(?<=[.!?])\s+", topic):
        for match in re.finditer(r"[А-ЯІЇЄҐ][а-яіїєґ’'-]+", sentence):
            if match.start() > 0:
                word = match.group().lower()
                names.add(word[:max(4, len(word) - 2)])
    return names


def normalize_apostrophes(text):
    return re.sub(r"[’ʼ`‘]", "'", text)


def is_off_topic(text, topic):
    # few-shot sometimes writes about an example instead of the topic,
    # so at least half of the names from the topic must be in the text.
    # With only one name a single miss is weak evidence (e.g. "Донеччина" vs a city name), so skip.
    names = topic_names(normalize_apostrophes(topic))
    if len(names) < 2:
        return False
    text = normalize_apostrophes(text).lower()
    found = [name for name in names if name in text]
    return len(found) / len(names) < 0.5


def has_title(text):
    first_line = text.strip().split("\n")[0]
    return len(first_line.split()) <= 6 and not re.search(r"[.!?…:»\"]$", first_line)


def find_problems(text, target_words, reference_texts, topic, tolerance):
    problems = []
    n = count_words(text)
    if n < (1 - tolerance) * target_words or n > (1 + tolerance) * target_words:
        problems.append(f"length {n}/{target_words}")
    if is_off_topic(text, topic):
        problems.append("off topic")
    if has_title(text):
        problems.append("title")
    if re.search(r"[ыэъё]", text, re.I):
        problems.append("russian letters")
    elif not re.search(r"[іїєґ]", text, re.I):
        problems.append("not ukrainian")
    if META_PHRASES.search(text):
        problems.append("meta phrase")
    if MARKDOWN.search(text):
        problems.append("markdown")
    if COURT_HEADER.search(text):
        problems.append("court header")
    text_shingles = shingles(text)
    for ref in reference_texts:
        if text_shingles & shingles(ref):
            problems.append("copied 8+ words")
            break
    return problems


# ---------- commands ----------

def make_topics(args, keys):
    done = {row["target_id"] for row in read_jsonl(TOPICS_FILE)}
    for target in load_targets(args.pool_b, args.limit):
        if target["id"] in done or target.get("topic"):
            continue  # targets from Masha's dataset already have her topic
        if target["domain"] == "wikipedia" and target.get("title"):
            topic, source = target["title"], "title"
        else:
            court_note = COURT_NOTE if target["domain"] == "court" else ""
            prompt = TOPIC_PROMPT.format(court_note=court_note, text=target["text"])
            topic, _ = ask_model(keys, args.model, prompt, temperature=0.2, top_p=1.0, max_tokens=300)
            source = args.model
        append_jsonl(TOPICS_FILE, {"target_id": target["id"], "topic": topic, "topic_model": source})
        print(f"{target['id']}: {topic}")


def generate(args, keys):
    examples_by_domain = defaultdict(list)
    examples_by_id = {}
    if "few" in args.modes:
        for row in read_jsonl(args.pool_a):
            examples_by_domain[row["domain"]].append(row)
            examples_by_id[row["id"]] = row
    topics = {row["target_id"]: row["topic"] for row in read_jsonl(TOPICS_FILE)}
    done = {row["id"] for row in read_jsonl(GENERATED_FILE)}

    # continue attempt numbers after a restart, otherwise we would repeat the same seed
    last_attempt = defaultdict(int)
    for row in read_jsonl(REJECTED_FILE) + read_jsonl(EXCLUDED_FILE):
        last_attempt[row["id"]] = max(last_attempt[row["id"]], row["attempt"])

    total_tokens = 0
    for target in load_targets(args.pool_b, args.limit):
        topic = target.get("topic") or topics.get(target["id"])
        if not topic:
            print(f"{target['id']}: no topic, run `topics` first")
            continue
        target_words = count_words(target["text"])

        for mode in args.modes:
            gen_id = f"{target['id']}|{mode}|{args.model}"
            if gen_id in done:
                continue
            examples = []
            if mode == "few":
                if target.get("few_example_ids"):
                    examples = [examples_by_id[i] for i in target["few_example_ids"]]
                else:
                    examples = choose_examples(examples_by_domain[target["domain"]], target, args.k, args.seed)
            if target.get("prompts"):
                prompt = target["prompts"][mode]  # Masha's exact prompt, same as Claude got
            else:
                prompt = build_prompt(target["domain"], topic, target_words, examples)
            if args.dry_run:
                print(f"===== {gen_id}\n{prompt}\n")
                continue

            base_seed = int(hashlib.md5(gen_id.encode()).hexdigest(), 16) % 10**8
            first = last_attempt[gen_id] + 1
            for attempt in range(first, first + args.attempts):
                text, tokens = ask_model(keys, args.model, prompt, args.temperature, args.top_p,
                                         max_tokens=target_words * 3 + 200, seed=base_seed + attempt)
                total_tokens += tokens
                references = [target["text"]] + [ex["text"] for ex in examples]
                problems = find_problems(text, target_words, references, topic, args.length_tolerance)
                row = {
                    "id": gen_id,
                    "target_id": target["id"],
                    "domain": target["domain"],
                    "lang": "uk",
                    "mode": mode,
                    "generator": "lapathoniia-api",
                    "model_id": args.model,
                    "example_ids": [ex["id"] for ex in examples],
                    "topic": topic,
                    "prompt_source": "masha" if target.get("prompts") else "gen.py",
                    "target_origin": target.get("origin"),
                    "prompt_hash": hashlib.md5(prompt.encode()).hexdigest(),
                    "target_words": target_words,
                    "output_words": count_words(text),
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "seed": base_seed + attempt,
                    "attempt": attempt,
                    "date": datetime.now().isoformat(timespec="seconds"),
                    "text": text,
                }
                if not problems:
                    append_jsonl(GENERATED_FILE, row)
                    print(f"{gen_id}: ok (attempt {attempt})")
                    break
                row["problems"] = problems
                append_jsonl(REJECTED_FILE, row)
                print(f"{gen_id}: rejected {problems} (attempt {attempt})")

    if not args.dry_run:
        print(f"Tokens used: {total_tokens}. Saved texts: {len(read_jsonl(GENERATED_FILE))}")


def recheck(args):
    """Run the checks again on already saved texts (e.g. after adding a new check).
    Failed texts move to rejected.jsonl, so the next `generate` makes them again."""
    targets = {row["id"]: row for row in read_jsonl(args.pool_b)}
    examples = {row["id"]: row for row in read_jsonl(args.pool_a)}
    good = []
    for row in read_jsonl(GENERATED_FILE):
        references = [targets[row["target_id"]]["text"]] + [examples[i]["text"] for i in row["example_ids"]]
        problems = find_problems(row["text"], row["target_words"], references, row["topic"], args.length_tolerance)
        if problems:
            row["problems"] = problems
            append_jsonl(REJECTED_FILE, row)
            print(f"{row['id']}: rejected {problems}")
        else:
            good.append(row)
    with open(GENERATED_FILE, "w", encoding="utf-8") as f:
        for row in good:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Kept {len(good)} texts")


def rescue(args):
    """After a check was fixed: for texts still missing, take the earliest rejected attempt
    that passes the current checks (no new API calls, no manual choice)."""
    targets = {row["id"]: row for row in read_jsonl(args.pool_b)}
    examples = {row["id"]: row for row in read_jsonl(args.pool_a)}
    done = {row["id"] for row in read_jsonl(GENERATED_FILE)}
    by_id = defaultdict(list)
    for row in read_jsonl(REJECTED_FILE):
        if row["id"] not in done and row["target_id"] in targets:
            by_id[row["id"]].append(row)
    rescued = 0
    for gen_id, rows in by_id.items():
        for row in sorted(rows, key=lambda r: r["attempt"]):
            if any(i not in examples for i in row["example_ids"]):
                continue  # attempt used old pool A examples
            references = [targets[row["target_id"]]["text"]] + [examples[i]["text"] for i in row["example_ids"]]
            if not find_problems(row["text"], row["target_words"], references, row["topic"], args.length_tolerance):
                old_problems = row.pop("problems")
                append_jsonl(GENERATED_FILE, row | {"rescued_from": old_problems})
                print(f"{gen_id}: rescued attempt {row['attempt']} (was {old_problems})")
                rescued += 1
                break
    print(f"Rescued {rescued} texts")


def restore(args):
    """Put back the original (short) texts from out/replaced.jsonl for which regeneration failed."""
    done = {row["id"] for row in read_jsonl(GENERATED_FILE)}
    restored = 0
    for row in read_jsonl(OUT_DIR / "replaced.jsonl"):
        if row["id"] not in done:
            append_jsonl(GENERATED_FILE, row | {"regen_failed": True})
            restored += 1
    print(f"Restored {restored} original texts")


def make_review_file(args):
    groups = defaultdict(list)
    for row in read_jsonl(GENERATED_FILE):
        groups[(row["domain"], row["mode"])].append(row)
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "review.txt", "w", encoding="utf-8") as f:
        for (domain, mode), rows in sorted(groups.items()):
            for row in random.Random(args.seed).sample(rows, min(args.n, len(rows))):
                f.write(f"===== {domain} / {mode} / {row['id']}\nТема: {row['topic']}\n\n{row['text']}\n\n")
    print(f"Saved to {OUT_DIR / 'review.txt'}")


def main():
    load_dotenv(".env")  # .env from the folder where you run the script
    parser = argparse.ArgumentParser(description="Generate AI texts for the Ukrainian AI detection dataset")
    parser.add_argument("command", choices=["models", "topics", "generate", "recheck", "rescue", "restore", "sample"])
    parser.add_argument("--model", default=os.getenv("MODEL"))
    parser.add_argument("--pool-a", default="pool_a.jsonl", help="human examples for few-shot")
    parser.add_argument("--pool-b", default="pool_b.jsonl", help="targets")
    parser.add_argument("--limit", type=int, help="targets per domain (pilot: 10)")
    parser.add_argument("--modes", nargs="+", default=["zero", "few"], choices=["zero", "few"])
    parser.add_argument("--k", type=int, default=3, help="examples in few-shot prompt")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--attempts", type=int, default=3, help="retries if checks fail")
    parser.add_argument("--length-tolerance", type=float, default=0.3, help="allowed length difference, 0.3 = ±30%%")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=20, help="texts per group for `sample`")
    parser.add_argument("--dry-run", action="store_true", help="only print prompts")
    args = parser.parse_args()

    if args.command == "sample":
        make_review_file(args)
        return
    if args.command == "recheck":
        recheck(args)
        return
    if args.command == "restore":
        restore(args)
        return
    if args.command == "rescue":
        rescue(args)
        return

    # API_KEYS=key1,key2,key3 in .env (one key in API_KEY also works)
    key_list = [key.strip() for key in os.getenv("API_KEYS", os.getenv("API_KEY", "")).split(",") if key.strip()]
    if not key_list:
        raise SystemExit("No API key, set API_KEYS in .env")
    keys = ApiKeys(key_list, os.getenv("BASE_URL"))
    try:
        if args.command == "models":
            for m in keys.client().models.list():
                print(m.id)
        elif args.command == "topics":
            make_topics(args, keys)
        elif args.command == "generate":
            generate(args, keys)
    except APIStatusError as e:
        print(f"API error {e.status_code}: {e.message}")
        print("Everything generated so far is saved in out/. Run the same command again to continue.")


if __name__ == "__main__":
    main()