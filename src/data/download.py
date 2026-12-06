"""Download the Open University Learning Analytics Dataset (OULAD) into data/raw/.

Usage (from the project root):
    python src/data/download.py          # download + extract (skips if all 7 CSVs exist)
    python src/data/download.py --force  # re-download and overwrite existing CSVs

Source: Kuzilek, Hlosta & Zdrahal (2017), Open University Learning Analytics
dataset, Scientific Data 4:170171. Licence: CC-BY 4.0.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

# UCI Machine Learning Repository mirror (dataset id 349).
URL = (
    "https://archive.ics.uci.edu/static/public/349/"
    "open+university+learning+analytics+dataset.zip"
)

EXPECTED_FILES = [
    "assessments.csv",
    "courses.csv",
    "studentAssessment.csv",
    "studentInfo.csv",
    "studentRegistration.csv",
    "studentVle.csv",
    "vle.csv",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def already_downloaded() -> bool:
    return all((RAW_DIR / name).exists() for name in EXPECTED_FILES)


def download(dest: Path) -> None:
    """Stream the zip to disk with a simple progress indicator."""
    print(f"Downloading {URL}")
    req = urllib.request.Request(URL, headers={"User-Agent": "oulad-downloader"})
    with urllib.request.urlopen(req) as response, open(dest, "wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="")
            else:
                print(f"\r  {done / 1e6:7.1f} MB", end="")
    print()


def extract(zip_path: Path, work_dir: Path) -> None:
    """Extract the zip, plus any zips nested inside it."""
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(work_dir)
    for inner in list(work_dir.rglob("*.zip")):
        with zipfile.ZipFile(inner) as zf:
            zf.extractall(inner.parent / inner.stem)
        inner.unlink()


def move_csvs(work_dir: Path) -> None:
    """Move the 7 OULAD CSVs into data/raw/, wherever they sit in the archive."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in EXPECTED_FILES:
        matches = [p for p in work_dir.rglob(name) if "__MACOSX" not in p.parts]
        if not matches:
            missing.append(name)
            continue
        shutil.move(str(matches[0]), RAW_DIR / name)
    if missing:
        sys.exit(f"ERROR: archive is missing expected files: {missing}")


def summarise() -> None:
    print(f"\nOULAD files in {RAW_DIR}:")
    for name in EXPECTED_FILES:
        path = RAW_DIR / name
        with open(path, "rb") as f:
            rows = sum(1 for _ in f) - 1  # minus header
        print(f"  {name:<25} {path.stat().st_size / 1e6:8.1f} MB  {rows:>11,} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download and overwrite existing CSVs")
    args = parser.parse_args()

    if already_downloaded() and not args.force:
        print(f"All OULAD files already present in {RAW_DIR}. Use --force to re-download.")
        summarise()
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        zip_path = tmp / "oulad.zip"
        try:
            download(zip_path)
        except Exception as exc:  # noqa: BLE001
            sys.exit(
                f"ERROR: download failed ({exc}).\n"
                "Check your internet connection, or get the data manually from "
                "https://archive.ics.uci.edu/dataset/349"
            )
        extract(zip_path, tmp / "extracted")
        move_csvs(tmp / "extracted")

    summarise()
    print("\nDone.")


if __name__ == "__main__":
    main()