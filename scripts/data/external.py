"""Load external data and preserve the benchmark's original pair splits."""
import csv
import gzip
import hashlib
import json
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DETECTION = ROOT / "data/final/detection"
LOCAL = ROOT / "data/final_inputs"
SPLITS = ("train", "val", "test")
PROMPTS = ROOT / "data/prompts"
UA = re.compile(r"[а-яіїєґ]", re.I)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        stream.write(content)
        temporary = Path(stream.name)
    temporary.replace(path)


def read_csv(path, required):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, mode="rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return list(reader)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def digest(text):
    normalized = unicodedata.normalize("NFKC", " ".join(text.casefold().split()))
    return hashlib.sha256(normalized.encode()).hexdigest()


def looks_ukrainian(text):
    letters = sum(char.isalpha() for char in text)
    return letters > 0 and len(UA.findall(text)) / letters >= 0.55 and bool(re.search(r"[іїєґ]", text, re.I))


def kaggle_rows(path):
    rows = []
    seen = set()
    for item in read_csv(path, ("id", "prompt_id", "model", "text")):
        if not all((item.get(key) or "").strip() for key in ("id", "prompt_id", "model", "text")):
            raise ValueError(f"{path}: empty input field")
        row_id = "kaggle:" + item["id"].strip()
        if row_id in seen:
            raise ValueError(f"{path}: duplicate id {row_id}")
        seen.add(row_id)
        text = item["text"].strip()
        rows.append(dict(id=row_id, pair_id="kaggle:" + item["prompt_id"].strip(), text=text,
                         generator=item["model"].strip(), label="ai", domain="name_that_llm",
                         source="Name That LLM train.csv", n_words=len(text.split())))
    return rows


def multitude_rows(path):
    rows = []
    seen = set()
    for item in read_csv(path, ("text", "split", "language", "multi_label")):
        text = item["text"].strip()
        language = item["language"].strip()
        generator = item["multi_label"].strip()
        if item["split"].strip() != "test" or language not in {"uk", "en"} or not text or not generator:
            continue
        fingerprint = digest(text)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        rows.append(dict(id=f"multitude:{fingerprint}", text=text, lang=language, generator=generator,
                         n_words=len(text.split()), label="human" if generator == "human" else "ai"))
    return rows


def thesis_rows(manifest):
    columns = ("document_id", "file", "source_url", "year", "provenance", "first_page", "last_page")
    rows, seen = [], set()
    for item in read_csv(manifest, columns):
        doc = item["document_id"].strip()
        year = int(item["year"])
        url = item["source_url"].strip()
        status = item["provenance"].strip()
        section = item.get("section", "").strip() or "excerpt"
        file = manifest.parent / item["file"]
        if not doc or not url or not 1900 <= year <= 2100:
            raise ValueError(f"{manifest}: missing document/source or invalid year")
        if status not in {"verified_human", "unknown"}:
            raise ValueError(f"{doc}: provenance must be verified_human or unknown")
        first = int(item["first_page"]) if item["first_page"].strip() else None
        last = int(item["last_page"]) if item["last_page"].strip() else None
        if file.suffix.lower() == ".pdf":
            if first is None or last is None or not 1 <= first <= last:
                raise ValueError(f"{doc}: supply an explicit inclusive PDF page range")
            try:
                text = subprocess.run(
                    ["pdftotext", "-nopgbrk", "-f", str(first), "-l", str(last), str(file), "-"],
                    check=True, capture_output=True, encoding="utf-8",
                ).stdout
            except FileNotFoundError as error:
                raise ValueError("Install Poppler pdftotext or supply a curated UTF-8 .txt excerpt") from error
        elif file.suffix.lower() == ".txt" and first is None and last is None:
            text = file.read_text(encoding="utf-8")
        else:
            raise ValueError(f"{doc}: use .pdf with pages or curated .txt with blank page fields")
        text = re.sub(r"(?<=\w)-[ \t]*\n(?=\w)", "", text)
        words = text.split()
        if len(words) < 150 or not looks_ukrainian(text):
            raise ValueError(f"{doc}: no usable Ukrainian excerpt of at least 150 words")
        # Balanced, non-overlapping chunks between 150 and 350 words.
        chunks = (len(words) + 349) // 350
        for index in range(chunks):
            chunk = " ".join(words[index * len(words) // chunks:(index + 1) * len(words) // chunks])
            row_id = f"thesis:{doc}:{section}:{index + 1}"
            if row_id in seen:
                raise ValueError(f"{manifest}: duplicate excerpt {row_id}")
            seen.add(row_id)
            rows.append(dict(id=row_id, pair_id=f"thesis:{doc}", text=chunk, domain="thesis",
                             date=str(year), source=url, provenance=status, section=section,
                             label="human" if status == "verified_human" else "unknown",
                             n_words=len(chunk.split())))
    return rows


def benchmark_splits():
    base = {split: read_jsonl(DETECTION / f"{split}.jsonl") for split in SPLITS}
    pairs = {}
    for split, rows in base.items():
        for row in rows:
            pair = row["pair_id"]
            if pairs.setdefault(pair, split) != split:
                raise ValueError(f"Pair crosses benchmark splits: {pair}")
    return base, pairs


def checked_generated(paths, pairs):
    seen = set()
    for path in paths:
        for row in read_jsonl(path):
            row_id, pair = row["id"], row["pair_id"]
            if pair not in pairs or row["split"] != pairs[pair] or row["label"] != "ai":
                raise ValueError(f"{row_id}: invalid generated split, pair or class")
            if row_id in seen or not row["text"].strip():
                raise ValueError(f"{row_id}: duplicate id or empty text")
            seen.add(row_id)
            yield row
