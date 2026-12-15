"""Output checks of the MamayLM generation (scripts/generation/mamay/gen.py), copied unchanged so that every extra
generator is filtered exactly like MamayLM. gen.py itself cannot be imported here: it needs openai and dotenv."""
import re

META_PHRASES = re.compile(r"^\s*(ось|звісно|звичайно|безумовно|гаразд)\b.{0,60}[:!]|сподіваюся,|згенерован", re.I | re.M)
MARKDOWN = re.compile(r"^\s*(#|\*\s|•)|\*\*", re.M)


def count_words(text):
    return len(text.split())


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
    text_shingles = shingles(text)
    for ref in reference_texts:
        if text_shingles & shingles(ref):
            problems.append("copied 8+ words")
            break
    return problems
