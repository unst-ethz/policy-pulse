"""Paths, symbol helpers and JSON Lines I/O shared by the SC scripts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

# Data lives under the gitignored <repo>/data folder; SC_DATA_DIR overrides it.
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("SC_DATA_DIR", REPO_ROOT / "data" / "sc_meeting_records"))
PDF_DIR = DATA_DIR / "pdf"
OLD_PDF_DIR = PDF_DIR / "old"

MEETINGS = DATA_DIR / "meetings.jsonl"
MEETING_RECORDS = DATA_DIR / "meeting_records.jsonl"
MEETING_PARAGRAPHS = DATA_DIR / "meeting_paragraphs.jsonl"
VOTE_EVENTS = DATA_DIR / "vote_events.jsonl"
EVENT_VOTES = DATA_DIR / "event_votes.jsonl"
COUNT_REPORT = DATA_DIR / "count_report.md"
STATEMENTS = DATA_DIR / "statements.jsonl"
COUNTRY_NAMES = DATA_DIR / "country_names.csv"  # reviewed by hand
STATEMENT_LINKS = DATA_DIR / "statement_links.jsonl"
LINKS_REVIEW = DATA_DIR / "links_review.csv"
STATEMENT_POSITIONS = DATA_DIR / "statement_positions.jsonl"
POSITIONS_REVIEW = DATA_DIR / "positions_review.md"

# UN library catalogue (MARC), cached by ingest/catalog.py so that count.py runs offline.
CATALOG_RAW = DATA_DIR / "catalog" / "raw"  # one JSON file per full MARC record
CATALOG_DRAFTS = DATA_DIR / "catalog_drafts.jsonl"
CATALOG_VOTES = DATA_DIR / "catalog_votes.jsonl"
CATALOG_SPEECHES = DATA_DIR / "catalog_speeches.jsonl"

def natural_key(symbol: str) -> list:
    """Returns a sort key: S/PV.9800 < S/PV.9800(Resumption1) < S/PV.10001."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", symbol)]


_RESUMPTION = re.compile(r"\s*\(\s*Resumption\s*(\d+)\s*\)", re.I)
_PV_NUMBER = re.compile(r"S/PV\.(\d+)")


def ods_symbol(marc_symbol: str) -> str:
    """Converts 'S/PV.9908 (Resumption 1)' to 'S/PV.9908(Resumption1)', the ODS form."""
    return _RESUMPTION.sub(lambda m: f"(Resumption{m.group(1)})", marc_symbol.strip())


def meeting_number(symbol: str) -> int | None:
    """Returns the number in 'S/PV.9908(Resumption1)' (9908), or None."""
    m = _PV_NUMBER.search(symbol)
    return int(m.group(1)) if m else None


def resumption(symbol: str) -> int | None:
    """Returns the resumption number in 'S/PV.9908(Resumption1)' (1), or None."""
    m = re.search(r"Resumption\s*(\d+)", symbol, re.I)
    return int(m.group(1)) if m else None


def resolution_number(resolution: str | None) -> str | None:
    """Returns '2774' for 'S/RES/2774(2025)', or None."""
    m = re.match(r"S/RES/(\d+)", resolution or "")
    return m.group(1) if m else None


def pdf_path(symbol: str) -> Path:
    """Returns the local path of the PDF of a meeting record."""
    return PDF_DIR / (symbol.replace("/", "_") + ".pdf")


def docs_url(symbol: str) -> str:
    """Returns the public URL of a UN document."""
    return f"https://docs.un.org/{symbol}"


def read_jsonl(path: Path) -> list[dict]:
    """Returns all rows of a JSON Lines file, or [] if the file does not exist."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Yields the rows of a JSON Lines file one at a time."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    """Writes rows atomically (temporary file, then rename) and returns the row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def sha256_file(path: Path) -> str:
    """Returns the hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
