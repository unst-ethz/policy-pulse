"""Paths, symbol and id helpers shared by the SC scripts. The data itself is in MongoDB (db.py)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

# Files that stay files (PDFs, model weights, tool I/O, reports for people) live under the
# gitignored <repo>/data folder; SC_DATA_DIR overrides it.
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("SC_DATA_DIR", REPO_ROOT / "data" / "sc_meeting_records"))
PDF_DIR = DATA_DIR / "pdf"
OLD_PDF_DIR = PDF_DIR / "old"
COUNT_REPORT = DATA_DIR / "count_report.md"
LINKS_REVIEW = DATA_DIR / "links_review.csv"
POSITIONS_REVIEW = DATA_DIR / "positions_review.md"

# Council year 80 = 2025. The SC has no session; the year comes from the date.
FIRST_COUNCIL_YEAR = 1946
PERMANENT_MEMBERS = frozenset({"CHN", "FRA", "GBR", "RUS", "USA"})  # Charter, Article 23


def council_year(date: datetime) -> int:
    """Returns the Council year of a date: 24 Feb 2025 gives 80."""
    return date.year - FIRST_COUNCIL_YEAR + 1


def to_date(iso: str) -> datetime:
    """Returns midnight UTC of an ISO date ('2025-02-24'), or the time of an ISO time."""
    dt = datetime.fromisoformat(iso)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def vote_event_id(meeting: str, seq: int) -> str:
    """Returns the id of the seq-th vote of a meeting: 'S/PV.9866#v2'."""
    return f"{meeting}#v{seq}"


def statement_id(meeting: str, seq: int) -> str:
    """Returns the id of the seq-th statement of a meeting: 'S/PV.9866#s7'."""
    return f"{meeting}#s{seq}"


def now() -> datetime:
    """Returns the current UTC time, to the millisecond (the precision of a BSON date)."""
    t = datetime.now(timezone.utc)
    return t.replace(microsecond=t.microsecond // 1000 * 1000)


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


def rows_sha256(rows: list[dict]) -> str:
    """Returns the SHA-256 of rows as canonical JSON: a fingerprint of the data a run used."""
    payload = "\n".join(
        json.dumps(r, sort_keys=True, ensure_ascii=False, default=str) for r in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
