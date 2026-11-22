"""Collect human-written Ukrainian Wikipedia passages (pre-2022 revisions).

Pipeline:
1. Stream HF `wikimedia/wikipedia` 20231101.uk (only snapshot on HF) to get a
   seeded random sample of candidate article ids/titles (reservoir sampling over
   the first N_STREAM articles), pre-filtering by title and current length.
2. For each candidate, fetch the last revision made on or before 2021-12-31
   via the MediaWiki API (so the text is pre-ChatGPT / pre-2022), render it with
   action=parse and extract clean prose paragraphs.
3. Build one 150-500 word passage per article, cut at sentence boundaries.

Output: data/raw/wikipedia.jsonl
"""
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from datasets import load_dataset

SEED = 42
N_STREAM = 300_000
N_CANDIDATES = 1600
TARGET = 520
CUTOFF = "2021-12-31T23:59:59Z"
SNAPSHOT_DATE = "2021-12-31"
SOURCE = "ukwiki-rev-asof-20211231"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "wikipedia.jsonl"
API = "https://uk.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "ukr-nlp-course-research/0.1 (educational project; python-requests)"}

MONTHS = "січня|лютого|березня|квітня|травня|червня|липня|серпня|вересня|жовтня|листопада|грудня"
BAD_TITLE = [
    re.compile(r"^Список"), re.compile(r"^Перелік"), re.compile(r"\(значення\)"),
    re.compile(r"^\d{1,4}( до н\. е\.)?$"), re.compile(r"^\d{1,4}(-ті| рік| роки)"),
    re.compile(rf"^\d{{1,2}} ({MONTHS})$"), re.compile(r"^(I|V|X|L|C|M)+ (століття|тисячоліття)"),
    re.compile(r"^Хронологія"), re.compile(r"^Дискографія"), re.compile(r"^Фільмографія"),
    re.compile(r"\d{4}( |–|-)\d{2,4}"),  # season pages like "Чемпіонат 2010—2011"
    re.compile(r"(Чемпіонат|Кубок|сезон|Олімпійські ігри|Вибори)"),
]
STOP_SECTIONS = {"див. також", "примітки", "джерела", "посилання", "література",
                 "виноски", "галерея", "джерела та література", "примітки та джерела",
                 "зовнішні посилання", "бібліографія", "праці", "твори", "фільмографія",
                 "дискографія", "нагороди", "склад", "статистика", "посилання та джерела"}
BUCKET_CAPS = {"settlement": 60, "species": 45, "sport": 45, "person": 130, "media": 60}


def bad_title(t):
    return any(p.search(t) for p in BAD_TITLE)


def sample_candidates():
    ds = load_dataset("wikimedia/wikipedia", "20231101.uk", split="train", streaming=True)
    rng = random.Random(SEED)
    res = []
    seen = 0
    for i, ex in enumerate(ds):
        if i >= N_STREAM:
            break
        t = ex["title"]
        if bad_title(t):
            continue
        nw = len(ex["text"].split())
        if nw < 250:  # stub-ish in current version too
            continue
        seen += 1
        item = (ex["id"], t)
        if len(res) < N_CANDIDATES:
            res.append(item)
        else:
            j = rng.randint(0, seen - 1)
            if j < N_CANDIDATES:
                res[j] = item
        if i % 50000 == 0:
            print(f"streamed {i}, eligible {seen}", file=sys.stderr)
    rng.shuffle(res)
    return res


def api(session, **params):
    params.update(format="json", formatversion=2)
    for attempt in range(4):
        try:
            r = session.get(API, params=params, timeout=40)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def old_revision(session, pageid):
    j = api(session, action="query", prop="revisions", pageids=pageid, rvlimit=1,
            rvstart=CUTOFF, rvdir="older", rvprop="ids|timestamp")
    try:
        rev = j["query"]["pages"][0]["revisions"][0]
        return rev["revid"], rev["timestamp"]
    except (TypeError, KeyError, IndexError):
        return None


def bucket(cats):
    c = " ".join(cats).lower()
    if any(k in c for k in ("населені_пункти", "села_", "селища", "міста_", "хутори")):
        return "settlement"
    if any(k in c for k in ("види,_описані", "таксони", "_роду_", "комахи", "рослини_", "птахи_", "риби_", "павуки", "жуки")):
        return "species"
    if any(k in c for k in ("футбол", "хокеїст", "спортсмен", "легкоатлет", "тенісист", "борці", "боксери", "гравці")):
        return "sport"
    if any(k in c for k in ("народились_", "персоналії", "померли_")):
        return "person"
    if any(k in c for k in ("фільми_", "альбоми", "пісні", "сингли", "серіали", "відеоігри")):
        return "media"
    return "other"


SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[«\"(А-ЯІЇЄҐA-Z0-9])")


def clean_text(s):
    s = re.sub(r"\[\s*(\d+|[a-zа-я]|прим\.?\s*\d*|джерело\?|хто\?|коли\?|уточнити|\.\.\.)\s*\]", "", s)
    s = re.sub(r"\[[^\]]{0,40}\]", "", s)
    s = s.replace("\xa0", " ").replace("​", "").replace("́", "")
    s = re.sub(r"\(?\s*прослухати\s*\)?", "", s)
    s = re.sub(r"(МФА|IPA)\s*:\s*\[?[^;,()]*\]?", "", s)
    s = re.sub(r"\(\s*[;,:]\s*", "(", s)
    s = re.sub(r"\(\s*[;,]?\s*\)", "", s)
    s = re.sub(r"\s+([,.;:!?)])", r"\1", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def extract_paragraphs(html):
    soup = BeautifulSoup(html, "html.parser")
    root = soup.find("div", class_="mw-parser-output") or soup
    for sel in ["sup", "span.mw-editsection", "style", "script", "table", "math",
                "span.mwe-math-element", "#coordinates", "span.geo", ".noprint",
                "span.reference", "figure", "audio", "span.IPA"]:
        for el in root.select(sel):
            el.decompose()
    paras = []
    for el in root.find_all(recursive=False):
        name = el.name
        heading = None
        if name in ("h2", "h3"):
            heading = el.get_text(" ", strip=True)
        elif name == "div" and "mw-heading" in (el.get("class") or []):
            h = el.find(["h2", "h3"])
            heading = h.get_text(" ", strip=True) if h else None
        if heading is not None:
            if heading.strip().lower() in STOP_SECTIONS:
                break
            paras.append(None)  # section break marker
            continue
        if name != "p":
            continue
        txt = clean_text(el.get_text(" ", strip=False))
        txt = re.sub(r"\s*\n\s*", " ", txt)
        if len(txt.split()) < 12 or txt.endswith(":"):
            continue
        if re.search(r"[{}|]|\bdisplaystyle\b", txt):
            continue
        letters = sum(ch.isalpha() for ch in txt)
        cyr = sum("а" <= ch.lower() <= "я" or ch in "іїєґІЇЄҐ" for ch in txt)
        if letters == 0 or cyr / letters < 0.6:
            continue
        paras.append(txt)
    return [p for p in paras if p]


def build_passage(paras, rng):
    lo, hi = (150, rng.randint(200, 300)) if rng.random() < 0.6 else (150, rng.randint(300, 500))
    out_paras, n = [], 0
    for p in paras:
        sents = SENT_SPLIT.split(p)
        cur = []
        for s in sents:
            w = len(s.split())
            if n + w > hi:
                break
            cur.append(s)
            n += w
        if cur:
            out_paras.append(" ".join(cur))
        if len(cur) < len(sents):
            break
    text = "\n\n".join(out_paras).strip()
    if not text or text[-1] not in ".!?…»)\"":
        return None
    nw = len(text.split())
    return text if lo <= nw <= 500 else None


def main():
    cands = sample_candidates()
    print(f"{len(cands)} candidates", file=sys.stderr)
    session = requests.Session()
    session.headers.update(HEADERS)
    rng = random.Random(SEED)
    counts = {}
    records = []
    stats = {"no_old_rev": 0, "disambig": 0, "stub": 0, "cap": 0, "short": 0, "fail": 0}
    for k, (pid, title) in enumerate(cands):
        if len(records) >= TARGET:
            break
        rv = old_revision(session, pid)
        if not rv:
            stats["no_old_rev"] += 1
            continue
        revid, ts = rv
        j = api(session, action="parse", oldid=revid, prop="text|categories|properties",
                disablelimitreport=1, disableeditsection=1)
        if not j or "parse" not in j:
            stats["fail"] += 1
            continue
        p = j["parse"]
        props = p.get("properties") or {}
        if "disambiguation" in props or (isinstance(props, list) and any(x.get("name") == "disambiguation" for x in props)):
            stats["disambig"] += 1
            continue
        cats = [c.get("category", "") for c in p.get("categories", [])]
        if any(("Незавершені_статті" in c) or ("Неоднозначні" in c) or ("Списки" in c) for c in cats):
            stats["stub"] += 1
            continue
        b = bucket(cats)
        if b in BUCKET_CAPS and counts.get(b, 0) >= BUCKET_CAPS[b]:
            stats["cap"] += 1
            continue
        paras = extract_paragraphs(p["text"])
        text = build_passage(paras, rng)
        if not text:
            stats["short"] += 1
            continue
        counts[b] = counts.get(b, 0) + 1
        records.append({
            "id": f"wiki_{len(records):06d}", "domain": "wikipedia", "lang": "uk",
            "source": SOURCE, "doc_id": str(pid), "title": p.get("title", title),
            "date": SNAPSHOT_DATE, "text": text, "n_words": len(text.split()),
            "revid": revid, "rev_timestamp": ts, "topic_bucket": b,
        })
        if k % 25 == 0:
            print(f"[{k}] kept {len(records)} {stats} {counts}", file=sys.stderr)
        time.sleep(0.05)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ns = [r["n_words"] for r in records]
    print(f"wrote {len(records)} -> {OUT}", file=sys.stderr)
    print(f"min {min(ns)} median {statistics.median(ns)} max {max(ns)} "
          f"150-300: {sum(150 <= x <= 300 for x in ns)}", file=sys.stderr)
    print(f"stats {stats} buckets {counts}", file=sys.stderr)


if __name__ == "__main__":
    main()
