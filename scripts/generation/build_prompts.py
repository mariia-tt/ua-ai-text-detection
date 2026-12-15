"""Build zero-shot and few-shot generation prompts for Pool B targets.

Topic source per domain:
  news, fiction -> Step-0 neutral description (data/topics/{domain}.jsonl, field "topic")
  wikipedia     -> article title
  court         -> case_type (no personal data)

Few-shot: k=3 examples drawn from Pool A of the same domain, per-target seed
(seed = f"{SEED}-{target_id}") -> reproducible and different per request.
Zero-shot and few-shot share the same target/topic/N, so they differ only by the examples block.

Usage: python -m scripts.generation.build_prompts [--pilot] [domains...]
Output: data/prompts/{domain}_{mode}.jsonl
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "splits"
TOPICS = ROOT / "data" / "topics"
OUT = ROOT / "data" / "prompts"
SEED = 42
K = 3
DOMAINS = ["news", "fiction", "wikipedia", "court"]
GENRE = {
    "news": "новинна стаття",
    "fiction": "уривок художньої прози",
    "wikipedia": "стаття для енциклопедії",
    "court": "фрагмент судового рішення",
}

ZERO_SHOT = """Напиши {genre} українською мовою на таку тему:

{topic}

Вимоги:
- Обсяг: приблизно {n} слів.
- Пиши лише основний текст: без заголовка, без вступних чи заключних коментарів, без пояснень, без markdown-розмітки та списків.
- Не звертайся до читача й не пиши, що це згенерований текст."""

FEW_SHOT = """Нижче наведено кілька прикладів текстів, написаних людьми ({genre}). Уважно вивчи їхній стиль: довжину й будову речень, лексику, тон, ритм, спосіб структурувати текст.

{examples}

Тепер напиши новий текст у тому самому стилі ({genre}) українською мовою на таку тему:

{topic}

Вимоги:
- Перейми стиль прикладів, але не копіюй їхні фрази, сюжет і факти.
- Обсяг: приблизно {n} слів.
- Пиши лише основний текст: без заголовка, без вступних чи заключних коментарів, без пояснень, без markdown-розмітки та списків."""


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def topic_for(domain, r, topics):
    if domain == "wikipedia":
        return r["title"]
    if domain == "court":
        return r["case_type"].replace("…", "").strip()
    return topics[r["id"]]


def build(domain, pilot_only):
    pool_a = load(SPLITS / f"{domain}_poolA.jsonl")
    pool_b = load(SPLITS / f"{domain}_poolB.jsonl")
    if pilot_only:
        pool_b = [r for r in pool_b if r.get("pilot")]
    topics = {}
    if domain in ("news", "fiction"):
        topics = {t["id"]: t["topic"] for t in load(TOPICS / f"{domain}.jsonl")}

    out = {"zero_shot": [], "few_shot": []}
    for r in pool_b:
        topic = topic_for(domain, r, topics)
        n = r["n_words"]
        base = {"target_id": r["id"], "domain": domain, "lang": "uk", "topic": topic,
                "target_n_words": n, "length_range": [round(n * 0.85), round(n * 1.15)]}
        out["zero_shot"].append({**base, "gen_id": f"{r['id']}__zs", "mode": "zero_shot",
                                 "example_ids": [], "seed": None,
                                 "prompt": ZERO_SHOT.format(genre=GENRE[domain], topic=topic, n=n)})
        seed = f"{SEED}-{r['id']}"
        ex = random.Random(seed).sample(pool_a, K)
        blocks = "\n\n".join(f"<приклад_{i}>\n{e['text']}\n</приклад_{i}>" for i, e in enumerate(ex, 1))
        out["few_shot"].append({**base, "gen_id": f"{r['id']}__fs", "mode": "few_shot",
                                "example_ids": [e["id"] for e in ex], "seed": seed,
                                "prompt": FEW_SHOT.format(genre=GENRE[domain], examples=blocks,
                                                          topic=topic, n=n)})
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "_pilot" if pilot_only else ""
    for mode, rows in out.items():
        with open(OUT / f"{domain}_{mode}{suffix}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{domain}: {len(pool_b)} targets x 2 modes")


if __name__ == "__main__":
    args = sys.argv[1:]
    pilot = "--pilot" in args
    doms = [a for a in args if a != "--pilot"] or DOMAINS
    for d in doms:
        build(d, pilot)
