"""Recreate the expanded thesis excerpts from archived source PDFs."""
import argparse
from collections import defaultdict
from hashlib import file_digest, sha256
import re
import subprocess
from pathlib import Path
import shutil
import tempfile

from scripts.data.external import LOCAL, ROOT, looks_ukrainian, read_csv
from .thesis_temporal import WORDS

INTRO = re.compile(r"^\s*В\s*С\s*Т\s*У\s*П\s*$", re.I)
BACKGROUND = re.compile(
    r"^\s*(?:РОЗДІЛ\s*1\b|1[. ]*\s+[А-ЯІЇЄҐ]{3,}[ А-ЯІЇЄҐ’ʼ-]*$"
    r"|1\.1[. ]+\s*(?:[А-ЯІЇЄҐ]|опис|аналіз|огляд|постановка|дослідження))"
)
HEADER_OR_CAPTION = re.compile(
    r"^\s*(?:Рис(?:унок|\.)?\s*\d|Табл(?:иця|\.)?\s*\d|Висновки до|Додаток|ВИСНОВКИ)\b", re.I
)


def read_pages(path):
    text = subprocess.check_output(
        ["pdftotext", "-layout", "-f", "1", "-l", "29", str(path), "-"], encoding="utf-8",
    )
    return [[s.strip() for s in page.splitlines() if s.strip() and not s.strip().isdigit()]
            for page in text.split("\f")]


def make_excerpt(flat, start, stop):
    eligible = []
    for page, line in flat[start:stop]:
        if HEADER_OR_CAPTION.search(line):
            if eligible:
                break
            continue
        if line.isupper() or re.match(r"^\d(?:\.\d+)*\.?\s", line):
            continue
        if re.search(r"[.·…]{5,}|\s{5,}\S+\s{5,}", line):
            if eligible:
                break
            continue
        eligible.append((page, line))
        blob = "\n".join(text for _, text in eligible)
        blob = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", blob)
        words = blob.split()
        if len(words) >= WORDS:
            excerpt = " ".join(words[:WORDS])
            if looks_ukrainian(excerpt):
                return {"text": excerpt, "first_page": eligible[0][0], "last_page": page}
            break


def extract(path):
    flat = [(n, line) for n, lines in enumerate(read_pages(path), 1) for line in lines if n >= 4]
    for i, (intro_page, line) in enumerate(flat):
        if not INTRO.fullmatch(line):
            continue
        for j in range(i+1, len(flat)):
            bg_page, bg = flat[j]
            if bg_page > intro_page + 5:
                break
            if not BACKGROUND.search(bg) or re.search(r"[.·…]{5,}", bg):
                continue
            if bg_page <= intro_page:
                continue
            intro = make_excerpt(flat, i+1, j)
            if not intro:
                continue
            # Start at the first substantive paragraph following the heading, then take 170 words.
            end = next((k for k in range(j+1, len(flat)) if flat[k][0] > bg_page+1), len(flat))
            body = make_excerpt(flat, j+1, end)
            if body:
                return {"introduction": intro, "background": body}
    return None


def text_checksum(text):
    return sha256(text.strip().encode("utf-8")).hexdigest()


def restore_document(document_id, rows, output, pdf_dir):
    first = rows[0]
    paths = {r["section"]: output / r["file"] for r in rows}
    if any(not p.resolve().is_relative_to(output.resolve()) for p in paths.values()):
        raise ValueError(f"Excerpt path escapes the output directory for {document_id}")
    if all(paths[r["section"]].is_file()
           and text_checksum(paths[r["section"]].read_text(encoding="utf-8")) == r["excerpt_sha256"]
           for r in rows):
        return

    with tempfile.TemporaryDirectory() as folder:
        pdf = pdf_dir / f"{document_id}.pdf" if pdf_dir else Path(folder) / "source.pdf"
        if not pdf.is_file():
            if pdf_dir:
                raise FileNotFoundError(pdf)
            subprocess.run(
                ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                 "--max-time", "90", "--output", str(pdf), first["asset_url"]],
                check=True,
            )
        with pdf.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != first["pdf_sha256"]:
            raise ValueError(f"{document_id}: archived PDF checksum differs from the manifest")
        extracted = extract(pdf)
    if not extracted:
        raise ValueError(f"{document_id}: could not extract both sections")
    for row in rows:
        section = row["section"]
        expected_pages = (int(row["pdf_start_page"]), int(row["pdf_end_page"]))
        excerpt = extracted[section]
        if (text_checksum(excerpt["text"]) != row["excerpt_sha256"]
                or (excerpt["first_page"], excerpt["last_page"]) != expected_pages):
            raise ValueError(f"{document_id}: extracted {section} differs from the manifest")
    for section, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(extracted[section]["text"] + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/lpnu_temporal_expanded/manifest.csv")
    parser.add_argument("--output", type=Path, default=LOCAL / "lpnu_temporal_expanded")
    parser.add_argument("--pdf-dir", type=Path, help="Use local PDFs named by document_id")
    args = parser.parse_args()
    rows = read_csv(args.manifest, (
        "document_id", "file", "section", "asset_url", "pdf_sha256",
        "pdf_start_page", "pdf_end_page", "excerpt_sha256",
    ))
    by_doc = defaultdict(list)
    for row in rows:
        by_doc[row["document_id"]].append(row)
    if not by_doc:
        raise ValueError("The manifest is empty")
    for doc, records in sorted(by_doc.items()):
        restore_document(doc, records, args.output, args.pdf_dir)
        print(f"{doc} verified", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    output_manifest = args.output / "manifest.csv"
    if args.manifest.resolve() != output_manifest.resolve():
        shutil.copyfile(args.manifest, output_manifest)
    print(output_manifest)


if __name__ == "__main__":
    main()
