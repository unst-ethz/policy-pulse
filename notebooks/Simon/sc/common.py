"""Shared paths and helpers for the SC scripts (fetch, catalog, paragraphs, record, count)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable, Iterator

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# notebooks/Simon/sc/common.py -> repo root is three levels up. Data goes under the repo-root
# /data folder, which is gitignored. SC_DATA_DIR overrides it (e.g. for a scratch run).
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
STATEMENTS = DATA_DIR / "statements.jsonl"  # step 2
COUNTRY_NAMES = DATA_DIR / "country_names.csv"  # step 4, reviewed by hand
STATEMENT_LINKS = DATA_DIR / "statement_links.jsonl"  # step 3
LINKS_REVIEW = DATA_DIR / "links_review.csv"
STATEMENT_POSITIONS = DATA_DIR / "statement_positions.jsonl"  # step 5
POSITIONS_REVIEW = DATA_DIR / "positions_review.md"

# UN library catalogue (MARC), cached by catalog.py so count.py runs offline.
CATALOG_RAW = DATA_DIR / "catalog" / "raw"  # one JSON file per full MARC record
CATALOG_DRAFTS = DATA_DIR / "catalog_drafts.jsonl"
CATALOG_VOTES = DATA_DIR / "catalog_votes.jsonl"
CATALOG_SPEECHES = DATA_DIR / "catalog_speeches.jsonl"

MARC_BIBS = "https://metadata.un.org/editor/api/marc/bibs/records"
ODS_ACCESS = "https://documents.un.org/api/symbol/access"

# The Council counts years since 1946: 80th year = 2025.
FIRST_YEAR = 1946


def council_year(calendar_year: int) -> int:
    return calendar_year - FIRST_YEAR + 1


def make_session() -> requests.Session:
    """HTTP session that retries with backoff on 429/5xx."""
    retry = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), respect_retry_after_header=True)  # fmt: skip
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def marc_search(session: requests.Session, search: str, page_limit: int = 1000) -> list[dict]:
    """Every brief record a MARC bibs search matches (paged)."""
    records, start = [], 1
    while True:
        params = {"search": search, "subtype": "all", "format": "brief", "start": start,
                  "limit": page_limit, "sort": "date", "direction": "desc"}  # fmt: skip
        resp = session.get(MARC_BIBS, params=params, timeout=120)
        resp.raise_for_status()
        batch = resp.json()["data"]
        if not batch:
            return records
        records.extend(batch)
        start += len(batch)


def natural_key(symbol: str) -> list:
    """Sort key that orders S/PV.9800 before S/PV.9800(Resumption1) before S/PV.10001."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", symbol)]


_RESUMPTION = re.compile(r"\s*\(\s*Resumption\s*(\d+)\s*\)", re.I)
_PV_NUMBER = re.compile(r"S/PV\.(\d+)")


def ods_symbol(marc_symbol: str) -> str:
    """'S/PV.9908 (Resumption 1)' -> 'S/PV.9908(Resumption1)' (the form ODS and docs.un.org use)."""
    return _RESUMPTION.sub(lambda m: f"(Resumption{m.group(1)})", marc_symbol.strip())


def meeting_number(symbol: str) -> int | None:
    m = _PV_NUMBER.search(symbol)
    return int(m.group(1)) if m else None


def resumption(symbol: str) -> int | None:
    m = re.search(r"Resumption\s*(\d+)", symbol, re.I)
    return int(m.group(1)) if m else None


def pdf_path(symbol: str) -> Path:
    return PDF_DIR / (symbol.replace("/", "_") + ".pdf")


def docs_url(symbol: str) -> str:
    return f"https://docs.un.org/{symbol}"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    """Write rows atomically (tmp file + rename), so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n
