"""Step 0: fetch Security Council meeting records (S/PV) and write their meetings.

MARC search (metadata.un.org) lists the records of a Council year; the English PDFs come from the
UN Official Document System (documents.un.org). Re-runs are idempotent: PDFs already on disk are
not downloaded again, and each meeting is updated by its symbol.

    uv run --group notebooks python -m sc.ingest.fetch --subset test          # Feb 2025 + Jan 2026
    uv run --group notebooks python -m sc.ingest.fetch --symbols S/PV.9866
    uv run --group notebooks python -m sc.ingest.fetch --subset all --years 80 81
    uv run --group notebooks python -m sc.ingest.fetch --refresh-provisional  # re-check provisional

Output: `meetings` (schema.Meeting, `_id` = ODS symbol) and the PDFs in data/…/pdf/. fetch.py
`$set`s the catalogue and download fields; statements.py adds `members`, `agenda_items` and
`n_statements` from the parsed record.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import time
import unicodedata

import pymupdf
import requests

from sc.common import (
    OLD_PDF_DIR,
    PDF_DIR,
    meeting_number,
    natural_key,
    now,
    ods_symbol,
    pdf_path,
    resumption,
    to_date,
)
from sc.db import MEETINGS, db, job_done
from sc.ingest.marc import ODS_ACCESS, make_session, marc_search

# Months that make up the test subset: the multi-vote stress case S/PV.9866 is on 24 Feb 2025.
TEST_MONTHS = ("2025-02", "2026-01")
DOWNLOAD_PAUSE_S = 1.0
FACT_KEYS = ("n_pages", "provisional", "text_sha256")


def list_records(session: requests.Session, years: list[int]) -> list[dict]:
    """Returns one catalogue entry per meeting record that MARC lists for the Council years."""
    rows = []
    for year in years:
        for r in marc_search(session, f"191__c:{year} AND 191__a:S/PV*"):
            rows.append(
                {
                    "undl_id": str(r["_id"]),
                    "symbol": ods_symbol(r["symbol"]),
                    "symbol_marc": r["symbol"],
                    "date": r["date"],
                    "title": r["title"],
                }
            )
    return rows


def save_meeting(entry: dict, ods: dict, meeting_type: str | None) -> None:
    """Writes the fields of a meeting that fetch.py owns (schema.Meeting)."""
    symbol = entry["symbol"]
    fields = {
        "source_dataset": "SC",
        "body": "SC",
        "session": None,
        "meeting_number": meeting_number(symbol),
        "resumption": resumption(symbol),
        "date": to_date(entry["date"]),
        "title": entry["title"],
        "record_type": "PV",
        "meeting_type": meeting_type,
        "source_used": "ods",
        "sources": {
            "ods": ods,
            "catalogue": {"undl_id": entry["undl_id"], "symbol": entry["symbol_marc"]},
        },
        "issues": pdf_issues(ods),
        "source_updated_at": None,  # the brief search result has no `updated`
    }
    on_insert = {"agenda_items": [], "n_statements": 0, "inserted_at": now()}
    db()[MEETINGS].update_one(
        {"_id": symbol}, {"$set": fields, "$setOnInsert": on_insert}, upsert=True
    )


def pdf_issues(ods: dict) -> list[dict]:
    """Returns the issues of a meeting's PDF: not published on ODS, or the download failed."""
    if ods["status"] == "missing":
        return [{"code": "pdf_missing", "detail": None}]
    if ods["status"] == "error":
        return [{"code": "pdf_error", "detail": ods.get("error")}]
    return []


# Private meetings get an "Official communiqué" in place of a verbatim record. Some covers print
# it without the accent ("Official Communique", S/PV.9910).
COMMUNIQUE = re.compile(r"communiqu[eé]", re.I)


def meeting_type_of(first_page: str) -> str:
    """Returns "private" if the cover page is an official communiqué, else "public"."""
    head = unicodedata.normalize("NFC", first_page[:2500])
    return "private" if COMMUNIQUE.search(head) else "public"


def pdf_facts(path) -> tuple[str, dict]:
    """Returns the meeting type and the PDF facts: pages, provisional flag, hash of the text."""
    with pymupdf.open(path) as doc:
        pages = [page.get_text() for page in doc]
    first = pages[0] if pages else ""
    head = first[:2500].lower()
    meeting_type = meeting_type_of(first)
    return meeting_type, {
        "n_pages": len(pages),
        "provisional": "provisional" in head,
        "text_sha256": hashlib.sha256("\f".join(pages).encode("utf-8")).hexdigest(),
    }


def download(session: requests.Session, symbol: str) -> bytes | None:
    """Returns the English PDF of `symbol` from ODS, or None if ODS has none (it sends HTML)."""
    resp = session.get(ODS_ACCESS, params={"s": symbol, "l": "en", "t": "pdf"}, timeout=120)
    resp.raise_for_status()
    if not resp.headers.get("content-type", "").startswith("application/pdf"):
        return None
    return resp.content


def fetch_one(
    session: requests.Session, symbol: str, ods: dict, meeting_type: str | None, refresh: bool
) -> tuple[dict, str | None, bool]:
    """Downloads or re-checks one record.

    Args:
        symbol: The meeting.
        ods: The stored `sources.ods` (or a new one).
        meeting_type: The stored meeting type, or None.
        refresh: Download again even if the PDF is on disk.

    Returns:
        The new `sources.ods`, the meeting type and whether the network was used.
    """
    path = pdf_path(symbol)
    if path.exists() and not refresh:
        if any(k not in ods for k in FACT_KEYS) or not meeting_type:
            meeting_type, facts = pdf_facts(path)
            ods = {k: v for k, v in ods.items() if k != "error"}
            return {**ods, **facts, "available": True, "status": "downloaded"}, meeting_type, False
        with pymupdf.open(path) as doc:  # cheap: page 1 only; applies a corrected type rule
            meeting_type = meeting_type_of(doc[0].get_text() if len(doc) else "")
        return ods, meeting_type, False

    base = {"symbol": symbol}
    try:
        content = download(session, symbol)
    except requests.RequestException as e:
        print(f"  error {symbol}: {e}", file=sys.stderr)
        keep = {k: v for k, v in ods.items() if k not in ("symbol", "available", "status")}
        error = {**base, "available": path.exists(), "status": "error", **keep,
                 "error": str(e)[:300]}  # fmt: skip
        return error, meeting_type, True
    if content is None:
        return {**base, "available": False, "status": "missing"}, meeting_type, True

    tmp = path.with_suffix(".pdf.tmp")
    tmp.write_bytes(content)
    meeting_type, facts = pdf_facts(tmp)
    new = {**base, "available": True, "status": "downloaded", **facts}
    if path.exists():
        old_hash = ods.get("text_sha256")
        if old_hash == facts["text_sha256"]:
            tmp.unlink()
            new |= {k: ods[k] for k in ("downloaded_at",) if k in ods}
            return {**new, "checked_at": now()}, meeting_type, True
        # The text changed (correction / reissue / final version): keep the old file aside.
        OLD_PDF_DIR.mkdir(parents=True, exist_ok=True)
        old_hash = (old_hash or "unknown")[:12]
        shutil.move(path, OLD_PDF_DIR / f"{path.stem}__{old_hash}.pdf")
        print(f"  changed {symbol}: {old_hash} -> {facts['text_sha256'][:12]}")
    tmp.replace(path)
    return {**new, "downloaded_at": now(), "checked_at": now()}, meeting_type, True


def select(rows: list[dict], args) -> list[dict]:
    """Returns the rows chosen by --symbols, --subset and --limit, in meeting order."""
    if args.symbols:
        wanted = {ods_symbol(s) for s in args.symbols}
        rows = [r for r in rows if r["symbol"] in wanted]
        missing = wanted - {r["symbol"] for r in rows}
        if missing:
            print(
                f"not in the MARC listing for years {args.years}: {sorted(missing)}",
                file=sys.stderr,
            )
    elif args.subset == "test":
        rows = [r for r in rows if r["date"][:7] in TEST_MONTHS]
    rows.sort(key=lambda r: natural_key(r["symbol"]))
    return rows[: args.limit] if args.limit else rows


def main() -> None:
    """Downloads the selected records and writes their meetings."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--years", type=int, nargs="+", default=[80, 81], help="Council years (80 = 2025)"
    )
    p.add_argument("--subset", choices=("test", "all"), default="test")
    p.add_argument("--symbols", nargs="+", help="only these meeting symbols (overrides --subset)")
    p.add_argument("--limit", type=int, help="at most N records (after selection)")
    p.add_argument(
        "--refresh-provisional",
        action="store_true",
        help="re-download records marked provisional and archive them if their text changed",
    )
    args = p.parse_args()

    session = make_session()
    listed = list_records(session, args.years)
    print(f"MARC: {len(listed)} meeting records for years {args.years}")
    selected = select(listed, args)
    print(f"selected: {len(selected)}")

    stored = {m["_id"]: m for m in db()[MEETINGS].find({}, {"sources.ods": 1, "meeting_type": 1})}
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    n_network, status = 0, {}
    for i, entry in enumerate(selected, 1):
        old = stored.get(entry["symbol"], {})
        ods = old.get("sources", {}).get("ods") or {
            "symbol": entry["symbol"], "available": False, "status": "missing"
        }  # fmt: skip
        refresh = args.refresh_provisional and ods.get("provisional", False)
        ods, meeting_type, hit = fetch_one(
            session, entry["symbol"], ods, old.get("meeting_type"), refresh
        )
        save_meeting(entry, ods, meeting_type)
        status[ods["status"]] = status.get(ods["status"], 0) + 1
        if hit:
            n_network += 1
            print(f"[{i}/{len(selected)}] {entry['symbol']}: {ods['status']}")
            time.sleep(DOWNLOAD_PAUSE_S)
    total = db()[MEETINGS].count_documents({"source_dataset": "SC"})
    print(f"network requests: {n_network}; selection status: {status}; meetings: {total}")
    job_done("fetch", selected=len(selected), meetings=total)


if __name__ == "__main__":
    main()
