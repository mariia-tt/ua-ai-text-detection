#!/usr/bin/env python
"""Collect human-written Ukrainian news & fiction passages from the lang-uk NER-UK corpus.

Sources (cloned into data/sources/ner-uk):
  * v1.0/data  -- BRUK (Brown Ukrainian corpus) excerpts. Same 262 texts as v2.0/data/bruk,
                  but with descriptive filenames: <Category>_<Author/Outlet>_<Title>_<Year>(q).
                  Category A = press (news / publicistic), I = fiction (prose).
  * v2.0/data/ng -- "Nashi Groshi" (nashigroshi.org) news items -> news.

Outputs: data/raw/news.jsonl, data/raw/fiction.jsonl
"""
import json
import os
import random
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "data", "sources", "ner-uk")
OUT = os.path.join(ROOT, "data", "raw")

MIN_W, MAX_W = 150, 500
CAP_PER_FILE = 5      # max passages per source file (excerpt)
CAP_PER_WORK = 6      # max passages per work (doc_id), e.g. book split into several excerpts
SEED = 13
rng = random.Random(SEED)

TERMINAL = ("."," !", "!", "?", "…", "»", "\"", ")", ":", ";", "”")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")


def nwords(t):
    return len(t.split())


# --------------------------------------------------------------------------- cleaning
def detok(line):
    """Undo NER-UK whitespace tokenization of a single line."""
    s = line
    s = re.sub(r"\s+([,.:;!?…%)\]»”])", r"\1", s)
    s = re.sub(r"([(\[«„“])\s+", r"\1", s)
    s = re.sub(r"\s+([’'])\s+(?=\w)", r"\1", s)  # apostrophes split off
    s = re.sub(r"(\w)\s+-\s+(\w)", r"\1-\2", s)   # hyphenated words (not dashes –/—)
    return s


def norm_ws(s):
    s = s.replace(" ", " ").replace("​", "").replace("﻿", "")
    s = re.sub(r"[ \t]+", " ", s)
    # drop sentences containing (possibly tokenized) URLs
    if re.search(r"https?:|www\.|https?\s*:\s*/\s*/", s):
        s = " ".join(x for x in re.split(r"(?<=[.!?])\s+", s)
                     if not re.search(r"https?\s*:|www\.", x))
    s = URL_RE.sub("", s)
    # residual tokenization / list-flattening artefacts
    s = re.sub(r"\s+;", ";", s)
    s = re.sub(r"(^|[;:]\s)\*\s+", r"\1", s)
    s = re.sub(r"«\s+", "«", s)
    s = re.sub(r"\s+»", "»", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def ends_sentence(s):
    s = s.rstrip()
    return bool(s) and (s[-1] in ".!?…" or re.search(r"[.!?…][»\"”)]+$", s) is not None)


def is_heading(line):
    w = nwords(line)
    if w == 0:
        return True
    if re.fullmatch(r"[\dIVXLC\*\.\s–—-]+", line):  # chapter numbers, *** separators
        return True
    if re.match(r"^(Розділ|Частина|Глава)\b", line) and w <= 6:
        return True
    return w <= 8 and not ends_sentence(line) and not line.startswith(("–", "—", "-"))


def paragraphs_from_raw(text):
    """Raw BRUK .txt: one paragraph per line."""
    return [norm_ws(l) for l in text.split("\n") if norm_ws(l)]


def paragraphs_from_tok(text):
    """Tokenized .tok.txt: one sentence per line, blank line between paragraphs."""
    paras = []
    for block in re.split(r"\n\s*\n", text):
        sents = [detok(norm_ws(l)) for l in block.split("\n") if norm_ws(l)]
        if sents:
            paras.append(" ".join(sents))
    return paras


def clean_paragraphs(paras, domain):
    """Drop headings/bylines; detect a leading title; repair truncated start/end."""
    title = None
    if paras and is_heading(paras[0]) and nwords(paras[0]) <= 15:
        title = paras[0].strip(" .")
    out = []
    for p in paras:
        if is_heading(p):
            continue
        if re.match(r"^(Фото|Автор|Джерело|Читайте також|Теги)\b", p) and nwords(p) <= 12:
            continue
        out.append(p)
    # excerpt may start mid-sentence: drop leading fragment until first sentence end
    if out and out[0][:1].islower():
        m = re.search(r"[.!?…][»\"”)]*\s+(?=[«\"–—A-ZА-ЯІЇЄҐ])", out[0])
        out[0] = out[0][m.end():] if m else ""
        if not out[0]:
            out = out[1:]
    # excerpt may end mid-sentence: trim trailing fragment
    while out and not ends_sentence(out[-1]):
        last = out[-1]
        idx = max(last.rfind(c) for c in ".!?…")
        if idx > 0 and idx > len(last) * 0.3:
            out[-1] = last[: idx + 1]
            # include closing quotes/brackets right after
            break
        out = out[:-1]
    return title, out


SENT_SPLIT = re.compile(r"(?<=[.!?…])([»\"”)]*)\s+(?=[«\"„–—(A-ZА-ЯІЇЄҐ0-9])")


def split_sentences(p):
    parts, last = [], 0
    for m in SENT_SPLIT.finditer(p):
        parts.append(p[last:m.start()] + m.group(1))
        last = m.end()
    parts.append(p[last:])
    return [x.strip() for x in parts if x.strip()]


# --------------------------------------------------------------------------- chunking
def chunk(paras):
    """Greedy chunking at paragraph (or sentence, for over-long paragraphs) boundaries.
    Target length sampled per chunk, skewed towards 150-300 words."""
    units = []  # (text, joiner_before)  joiner: "\n\n" new paragraph, " " same paragraph
    for p in paras:
        if nwords(p) > 220:
            sents = split_sentences(p)
            for i, s in enumerate(sents):
                units.append((s, "\n\n" if i == 0 else " "))
        else:
            units.append((p, "\n\n"))

    def new_target():
        return rng.choice([rng.randint(160, 300), rng.randint(160, 300), rng.randint(300, 470)])

    chunks, cur, curw, target = [], "", 0, new_target()
    for text, j in units:
        w = nwords(text)
        if cur and curw + w > MAX_W:
            chunks.append(cur)
            cur, curw, target = "", 0, new_target()
        if not cur:
            if j == " " and chunks:
                pass  # starting a chunk mid-paragraph at a sentence boundary is OK
            cur, curw = text, w
        else:
            cur += j + text
            curw += w
        if curw >= target:
            chunks.append(cur)
            cur, curw, target = "", 0, new_target()
    if cur:
        if curw >= MIN_W:
            chunks.append(cur)
        elif chunks and nwords(chunks[-1]) + curw <= MAX_W:
            chunks[-1] += "\n\n" + cur
    fixed = []
    for c in chunks:
        # never end a passage on a dialogue-introducing colon / unfinished paragraph
        while c and not ends_sentence(c):
            parts = c.rsplit("\n\n", 1)
            c = parts[0] if len(parts) == 2 else ""
        fixed.append(c)
    return [c for c in fixed if MIN_W <= nwords(c) <= MAX_W]


def select(chunks, cap):
    if len(chunks) <= cap:
        return chunks
    idx = sorted(rng.sample(range(len(chunks)), cap))
    return [chunks[i] for i in idx]


# --------------------------------------------------------------------------- language check
def is_ukrainian(t):
    ru = len(re.findall(r"[ыэъЫЭЪёЁ]", t))
    uk = len(re.findall(r"[іїєґІЇЄҐ]", t))
    letters = len(re.findall(r"[А-Яа-яІЇЄҐіїєґЁё]", t))
    if letters < 200:
        return False
    return ru <= 2 and uk / letters > 0.03 and ru / max(uk, 1) < 0.05


# --------------------------------------------------------------------------- sources
def bruk_meta(stem):
    """stem like 'I_Dashvar_1_Byti_ye_Makar_2011(5)' -> (work_id, title_translit, year)."""
    s = re.sub(r"\(\d+\)", "", stem)
    cat, rest = s.split("_", 1)
    years = re.findall(r"(?<!\d)(19\d\d|20\d\d)(?!\d)", rest)
    year = years[-1] if years else None
    toks = [t for t in rest.split("_") if not re.fullmatch(r"\d", t)]
    work = cat + "_" + "_".join(toks)
    return work, rest.replace("_", " "), year


def load_bruk():
    d = os.path.join(SRC, "v1.0", "data")
    files = defaultdict(dict)
    for f in os.listdir(d):
        if f.endswith(".tok.txt"):
            files[f[:-8]]["tok"] = f
        elif f.endswith(".txt"):
            files[f[:-4]]["raw"] = f
    docs = []
    for stem, fs in sorted(files.items()):
        cat = stem.split("_", 1)[0]
        if cat not in ("A", "I"):
            continue
        domain = "news" if cat == "A" else "fiction"
        if "raw" in fs:
            paras = paragraphs_from_raw(open(os.path.join(d, fs["raw"]), encoding="utf-8").read())
        else:
            paras = paragraphs_from_tok(open(os.path.join(d, fs["tok"]), encoding="utf-8").read())
        work, fname_title, year = bruk_meta(stem)
        docs.append(dict(domain=domain, source="ner-uk/bruk", file_id=stem,
                         doc_id="bruk:" + work, paras=paras, year=year, fname_title=fname_title))
    return docs


def load_ng():
    d = os.path.join(SRC, "v2.0", "data", "ng")
    docs = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".txt"):
            continue
        paras = paragraphs_from_raw(open(os.path.join(d, f), encoding="utf-8").read())
        docs.append(dict(domain="news", source="ner-uk/ng", file_id=f[:-4],
                         doc_id="ng:" + f[:-4], paras=paras, year=None, fname_title=None))
    return docs


# --------------------------------------------------------------------------- brown-uk
BROWN = os.path.join(ROOT, "data", "sources", "brown-uk")


def content_key(text, n=300):
    t = text.lower().replace("’", "").replace("'", "").replace("ʼ", "")
    return re.sub(r"[^а-яіїєґa-z0-9]+", "", t)[:n]


def load_brown_meta():
    import csv
    meta = {}
    with open(os.path.join(BROWN, "meta", "meta.csv"), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            meta[row["file"]] = row
    # work id: one ASCII id per (category, author, title)
    works = {}
    for f, row in sorted(meta.items()):
        key = (row["cat"], row["author_surname"].strip(), row["title"].strip())
        if key not in works:
            stem = re.sub(r"\.txt$", "", f)
            stem = "_".join(t for t in stem.split("_") if not re.fullmatch(r"\d", t))
            works[key] = stem
        row["work_id"] = works[key]
    return meta


def load_brown(meta, cats=("A", "I"), groups=("good", "so-so")):
    docs = []
    for g in groups:
        d = os.path.join(BROWN, "data", g)
        for f in sorted(os.listdir(d)):
            if not f.endswith(".txt") or f.split("_", 1)[0] not in cats:
                continue
            m = meta.get(f)
            if m is None:
                continue
            raw = open(os.path.join(d, f), encoding="utf-8").read()
            raw = re.sub(r"<[^>]+>", "", raw)  # stray markup, if any
            paras = paragraphs_from_raw(raw)
            docs.append(dict(domain="news" if f[0] == "A" else "fiction", source="brown-uk",
                             file_id=f[:-4], doc_id="bruk:" + m["work_id"], paras=paras,
                             year=(m["year"].strip()[:4] or None) if re.match(r"\d{4}", m["year"].strip()) else None,
                             title=m["title"].strip() or None, group=g,
                             ckey=content_key("\n".join(paras)),
                             fullkey=content_key("\n".join(paras), 10**9)))
    return docs


def attach_brown_meta(ner_docs, brown_docs):
    """Map NER-UK BRUK excerpts to brown-uk files by text content -> real title/year/work id."""
    idx = {b["ckey"][:120]: b for b in brown_docs}
    matched = 0
    for d in ner_docs:
        if d["source"] != "ner-uk/bruk":
            continue
        k = content_key("\n".join(d["paras"]))[:120]
        b = idx.get(k)
        if b is None:  # fallback: substring search on a slice
            probe = content_key("\n".join(d["paras"]), 400)[40:160]
            b = next((x for x in brown_docs if probe and probe in x["fullkey"]), None)
        if b is not None:
            d.update(doc_id=b["doc_id"], year=b["year"] or d["year"], title=b["title"])
            b["used_by_ner"] = True
            matched += 1
    return matched


# --------------------------------------------------------------------------- main
def dedup_key(t):
    return re.sub(r"[^\wіїєґ]+", "", t.lower())[:200]


def main():
    ner_docs = load_bruk() + load_ng()
    meta = load_brown_meta()
    brown_docs = load_brown(meta)
    print("matched NER-UK bruk docs to brown-uk meta:", attach_brown_meta(ner_docs, brown_docs),
          "/", sum(d["source"] == "ner-uk/bruk" for d in ner_docs))
    # supplement: brown-uk fiction not already in NER-UK (good quality group first)
    extra = [b for b in brown_docs if b["domain"] == "fiction" and not b.get("used_by_ner")]
    extra.sort(key=lambda b: (b["group"] != "good", b["file_id"]))
    docs = ner_docs + extra
    quota = {"fiction": 550, "news": 600}
    stats = defaultdict(int)
    by_domain = defaultdict(list)
    per_work = defaultdict(int)
    seen_exact, seen_near = set(), set()
    for doc in docs:
        if len(by_domain[doc["domain"]]) >= quota[doc["domain"]]:
            continue
        title, paras = clean_paragraphs(doc["paras"], doc["domain"])
        if not paras:
            stats["empty_doc"] += 1
            continue
        if doc["source"] == "ner-uk/bruk" and doc["domain"] == "news":
            # BRUK press: keep title line if detected
            pass
        total = nwords("\n\n".join(paras))
        if total < MIN_W:
            stats["short_doc"] += 1
            continue
        if total <= MAX_W:
            chunks = ["\n\n".join(paras)]
        else:
            chunks = chunk(paras)
        chunks = select(chunks, CAP_PER_FILE)
        for c in chunks:
            if per_work[doc["doc_id"]] >= CAP_PER_WORK:
                stats["work_cap"] += 1
                break
            if not is_ukrainian(c):
                stats["non_uk"] += 1
                continue
            k = dedup_key(c)
            if c in seen_exact or k in seen_near:
                stats["dup"] += 1
                continue
            seen_exact.add(c)
            seen_near.add(k)
            per_work[doc["doc_id"]] += 1
            by_domain[doc["domain"]].append(dict(
                domain=doc["domain"], lang="uk", source=doc["source"], doc_id=doc["doc_id"],
                title=doc.get("title") or title or doc.get("fname_title"), date=doc["year"],
                text=c, n_words=nwords(c), file_id=doc["file_id"]))
    os.makedirs(OUT, exist_ok=True)
    for domain, recs in by_domain.items():
        path = os.path.join(OUT, f"{domain}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for i, r in enumerate(recs):
                rec = {"id": f"{domain}_{i:06d}", **{k: r[k] for k in (
                    "domain", "lang", "source", "doc_id", "title", "date", "text", "n_words")},
                       "source_file": r["file_id"]}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        ws = sorted(r["n_words"] for r in recs)
        print(f"{domain}: n={len(recs)} docs={len({r['doc_id'] for r in recs})} "
              f"min={ws[0]} med={ws[len(ws)//2]} max={ws[-1]} "
              f"150-300={sum(150 <= w <= 300 for w in ws)} "
              f"by_source={dict((s, sum(r['source']==s for r in recs)) for s in {r['source'] for r in recs})}")
    print(dict(stats))


if __name__ == "__main__":
    sys.exit(main())
