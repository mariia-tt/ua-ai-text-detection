"""Download and verify the source PDFs listed in a thesis pilot manifest."""
import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from scripts.data.external import read_csv


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    downloads = {}
    for row in read_csv(args.manifest, ("file", "source_url", "pdf_sha256")):
        path = (args.manifest.parent / row["file"]).resolve()
        if not path.is_relative_to(args.manifest.parent.resolve()) or path.suffix.lower() != ".pdf":
            parser.error(f"Expected a PDF path inside the manifest directory: {path}")
        source = (row["source_url"], row["pdf_sha256"])
        if downloads.setdefault(path, source) != source:
            parser.error(f"Conflicting source information for {path}")
    for path, (url, expected) in downloads.items():
        if path.is_file():
            if checksum(path) != expected:
                parser.error(f"Existing file has a different checksum: {path}")
            print(f"{path.name} verified", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as cache:
            temp = Path(cache) / "download.pdf"
            with urlopen(url, timeout=60) as source, temp.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            if checksum(temp) != expected:
                parser.error(f"Downloaded file has a different checksum: {path}")
            temp.replace(path)
        print(f"{path.name} downloaded and verified", flush=True)


if __name__ == "__main__":
    main()
