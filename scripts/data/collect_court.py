"""Collect human-written Ukrainian court decision fragments (<=2021).

Source: Unified State Register of Court Decisions (ЄДРСР) open data.
  * metadata: HF mirror of the data.gov.ua open dataset, JoTalbot/ua-edrsr
    (one 250k-row parquet part per year, stored in data/sources/court/edrsr_meta/)
  * texts: official RTF files from od.reyestr.court.gov.ua (doc_url in metadata),
    fetched politely (1 request / ~0.8 s), cached in data/sources/court/rtf/

Steps:
  python -m scripts.data.collect_court sample     -> data/sources/court/sample.csv
  python -m scripts.data.collect_court download   -> data/sources/court/rtf/*.rtf
  python -m scripts.data.collect_court extract    -> data/raw/court.jsonl

Texts are already depersonalized in the register (ОСОБА_1 etc.) and are kept as is.
"""
import glob
import json
import os
import random
import re
import sys
import time
from collections import Counter

import pandas as pd
import requests
from striprtf.striprtf import rtf_to_text

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "data", "sources", "court")
META_DIR = os.path.join(SRC, "edrsr_meta")
RTF_DIR = os.path.join(SRC, "rtf")
SAMPLE_CSV = os.path.join(SRC, "sample.csv")
OUT = os.path.join(ROOT, "data", "raw", "court.jsonl")

SEED = 42
PER_CELL = 22  # per (year, court_form)

# justice_kind -> court_form, allowed judgment (document_type) codes
# judgment codes: 1 вирок, 2 постанова, 3 рішення, 4 судовий наказ, 5 ухвала
FORMS = {
    "1": ("civil", {"3"}),
    "2": ("criminal", {"1"}),
    "3": ("commercial", {"3", "2"}),
    "4": ("administrative", {"3", "2"}),
    "5": ("admin_offence", {"2"}),
}
FORM_PREFIX = {
    "civil": "цивільна справа",
    "criminal": "кримінальне провадження",
    "commercial": "господарська справа",
    "administrative": "адміністративна справа",
    "admin_offence": "справа про адміністративне правопорушення",
}


# ---------------------------------------------------------------- sample
def sample():
    rng = random.Random(SEED)
    rows = []
    for f in sorted(glob.glob(os.path.join(META_DIR, "*.parquet"))):
        df = pd.read_parquet(f, columns=["document_id", "court", "document_type", "decision_date",
                                         "justice_kind", "category", "source_url", "case_number"])
        df = df[df.source_url.notna() & df.category.notna() & df.decision_date.notna()]
        df["year"] = df.decision_date.str[:4].astype(int)
        df = df[df.year <= 2021]
        file_year = int(os.path.basename(f)[:4])
        df = df[df.year == file_year] if (df.year == file_year).sum() > 1000 else df
        for jk, (form, codes) in FORMS.items():
            sub = df[(df.justice_kind == jk) & df.document_type.isin(codes)]
            if sub.empty:
                continue
            # one per court first (diversity), then fill
            sub = sub.sample(frac=1, random_state=rng.randint(0, 10**6))
            first = sub.drop_duplicates("court")
            pick = first.head(PER_CELL)
            sub = sub.assign(court_form=form)
            pick = sub.loc[pick.index]
            rows.append(pick)
            print(os.path.basename(f), form, len(sub), "->", len(pick))
    out = pd.concat(rows)
    out.to_csv(SAMPLE_CSV, index=False)
    print("sample:", len(out))


# ---------------------------------------------------------------- download
def download():
    os.makedirs(RTF_DIR, exist_ok=True)
    df = pd.read_csv(SAMPLE_CSV, dtype=str)
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0 (research corpus collection; low rate)"
    n_ok = n_fail = 0
    for i, r in df.iterrows():
        path = os.path.join(RTF_DIR, f"{r.document_id}.rtf")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        try:
            resp = s.get(r.source_url, timeout=30)
            if resp.status_code == 200 and resp.content:
                with open(path, "wb") as fh:
                    fh.write(resp.content)
                n_ok += 1
            else:
                n_fail += 1
        except requests.RequestException:
            n_fail += 1
        time.sleep(0.8)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(df)} ok={n_ok} fail={n_fail}", flush=True)
    print(f"done ok={n_ok} fail={n_fail}")


# ---------------------------------------------------------------- extract
def spaced(word):
    return r"\s*".join(word)


START_RE = re.compile(
    r"(?:" + "|".join(spaced(w) for w in ["ВСТАНОВИВ", "УСТАНОВИВ", "ВСТАНОВИЛА", "УСТАНОВИЛА",
                                          "ВСТАНОВИЛИ", "ВСТАНОВИЛО"]) + r")\s*:?"
    r"|(?:суд|колегія суддів)\s+встановив\s*:", re.I)
END_RE = re.compile(
    r"^\s*(?:" + "|".join(spaced(w) for w in [
        "ВИРІШИВ", "ВИРІШИЛА", "ВИРІШИЛИ", "УХВАЛИВ", "УХВАЛИЛА", "ПОСТАНОВИВ", "ПОСТАНОВИЛА",
        "ПРИСУДИВ", "ПРИСУДИЛА", "ПОСТАНОВИЛИ", "УХВАЛИЛИ"]) + r")\s*:?", re.M)
SENT_RE = re.compile(r"(?<=[.!?;])\s+(?=[А-ЯІЇЄҐA-Z0-9«\"(])")


def rtf_text(path):
    raw = open(path, "rb").read()
    head = raw[:200].lower()
    if raw.lstrip().startswith(b"{\\rtf"):
        txt = rtf_to_text(raw.decode("cp1251", errors="ignore"), errors="ignore")
    else:  # occasionally HTML
        from bs4 import BeautifulSoup
        enc = "utf-8" if b"utf-8" in head else "cp1251"
        txt = BeautifulSoup(raw.decode(enc, errors="ignore"), "html.parser").get_text("\n")
    txt = txt.replace("\xa0", " ").replace("\r", "\n")
    return txt


def paragraphs(txt):
    paras = []
    for line in txt.split("\n"):
        line = re.sub(r"[ \t -​]+", " ", line).strip()
        if len(line.split()) >= 3:
            paras.append(line)
    return paras


def cut_fragment(paras, target, lo=150, hi=500):
    out, n = [], 0
    for p in paras:
        w = len(p.split())
        if n + w <= target or n < lo:
            if n + w > hi:  # cut paragraph at sentence boundary
                sents, keep = SENT_RE.split(p), []
                for s_ in sents:
                    if n + len(" ".join(keep + [s_]).split()) > min(hi, max(target, lo)):
                        break
                    keep.append(s_)
                if keep:
                    k = " ".join(keep)
                    out.append(k)
                    n += len(k.split())
                break
            out.append(p)
            n += w
        else:
            break
    return out, n


def case_type(form, category, full):
    cat = re.sub(r"\s+", " ", str(category)).strip().rstrip(",")
    cat = re.sub(r",?\s*з них$", "", cat)
    if len(cat) > 160:
        cat = cat[:160].rsplit(" ", 1)[0] + "…"
    cat = cat[:1].lower() + cat[1:]
    cat = re.sub(r",?\s*(у тому числі|з них)\s*:?$", "", cat).rstrip(":, ")
    art = ""
    code = {"criminal": r"(?:КК|Кримінального кодексу)", "admin_offence": r"(?:КУпАП|Кодексу України про адміністративні правопорушення)"}.get(form)
    if code:
        # most frequently cited article of the relevant code = the charge
        ms = re.findall(r"(?:ч\.\s*(\d+)\s*)?ст\.\s*(\d+(?:-\d+)?)\s*" + code, full)
        if ms:
            arts = Counter(a for _, a in ms)
            best = arts.most_common(1)[0][0]
            parts = Counter(p for p, a in ms if a == best and p)
            short = "КК" if form == "criminal" else "КУпАП"
            art = (f"ч.{parts.most_common(1)[0][0]} " if parts else "") + f"ст.{best} {short}"
    base = f"{FORM_PREFIX[form]}: {cat}"
    return f"{base} ({art})" if art else base


PLACEHOLDER_RE = re.compile(r"(ОСОБА|АДРЕСА|НОМЕР|ІНФОРМАЦІЯ|IНФОРМАЦIЯ)_\d+")


def extract():
    df = pd.read_csv(SAMPLE_CSV, dtype=str)
    rng = random.Random(SEED)
    recs, skipped = [], {}
    for _, r in df.iterrows():
        path = os.path.join(RTF_DIR, f"{r.document_id}.rtf")
        if not os.path.exists(path):
            skipped["no_file"] = skipped.get("no_file", 0) + 1
            continue
        full = rtf_text(path)
        m = START_RE.search(full)
        if not m:
            skipped["no_marker"] = skipped.get("no_marker", 0) + 1
            continue
        body = full[m.end():]
        e = END_RE.search(body)
        if e:
            body = body[:e.start()]
        paras = paragraphs(body)
        if sum(len(p.split()) for p in paras) < 150:
            skipped["short"] = skipped.get("short", 0) + 1
            continue
        target = rng.randint(160, 290) if rng.random() < 0.6 else rng.randint(300, 480)
        frag, n = cut_fragment(paras, target)
        text = "\n\n".join(frag)
        n = len(text.split())
        if n < 150 or n > 500:
            skipped["len"] = skipped.get("len", 0) + 1
            continue
        # skip text dominated by tables/numbers
        letters = sum(ch.isalpha() for ch in text)
        if letters / max(len(text), 1) < 0.6:
            skipped["nonalpha"] = skipped.get("nonalpha", 0) + 1
            continue
        recs.append({
            "domain": "court", "lang": "uk",
            "source": "ЄДРСР (reyestr.court.gov.ua open data; metadata via HF JoTalbot/ua-edrsr)",
            "doc_id": str(r.document_id), "title": None,
            "case_type": case_type(r.court_form, r.category, full),
            "court_form": r.court_form, "date": str(r.decision_date)[:10],
            "text": text, "n_words": n,
        })
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        for i, rec in enumerate(recs):
            rec = {"id": f"court_{i:06d}", **rec}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("written", len(recs), "skipped", skipped)


if __name__ == "__main__":
    {"sample": sample, "download": download, "extract": extract}[sys.argv[1]]()
