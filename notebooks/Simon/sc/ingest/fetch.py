"""Step 0: fetch Security Council meeting records (S/PV) and write a provenance manifest.

MARC search (metadata.un.org) lists the records of a Council year; the English PDFs come from the
UN Official Document System (documents.un.org). Re-runs are idempotent: PDFs already on disk are
not downloaded again, and the manifest is merged by symbol.

    uv run --with pymupdf python -m sc.ingest.fetch --subset test          # Feb 2025 + Jan 2026
    uv run --with pymupdf python -m sc.ingest.fetch --symbols S/PV.9866
    uv run --with pymupdf python -m sc.ingest.fetch --subset all --years 80 81
    uv run --with pymupdf python -m sc.ingest.fetch --refresh-provisional  # re-check provisional

Output: data/sc_meeting_records/meetings.jsonl (one row per record, key `symbol`) + pdf/.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
from datetime import datetime, timezone

import pymupdf
import requests

from sc.common import (
    MEETINGS,
    OLD_PDF_DIR,
    PDF_DIR,
    docs_url,
    meeting_number,
    natural_key,
    ods_symbol,
    pdf_path,
    read_jsonl,
    resumption,
    write_jsonl,
)
from sc.ingest.marc import ODS_ACCESS, make_session, marc_search

# Months that make up the test subset: the multi-vote stress case S/PV.9866 is on 24 Feb 2025.
TEST_MONTHS = ("2025-02", "2026-01")
DOWNLOAD_PAUSE_S = 1.0
FACT_KEYS = ("n_pages", "record_type", "provisional", "text_sha256")


def list_records(session: requests.Session, years: list[int]) -> list[dict]:
    """Returns one manifest row per meeting record that MARC lists for the Council years."""
    rows = []
    for year in years:
        for r in marc_search(session, f"191__c:{year} AND 191__a:S/PV*"):
            symbol = ods_symbol(r["symbol"])
            rows.append(
                {
                    "undl_id": str(r["_id"]),
                    "symbol": symbol,
                    "symbol_marc": r["symbol"],
                    "year": year,
                    "meeting_number": meeting_number(symbol),
                    "resumption": resumption(symbol),
                    "date": r["date"],
                    "title": r["title"],
                    "agendas": r.get("agendas") or [],
                }
            )
    return rows


def pdf_facts(path) -> dict:
    """Returns the page count, the provisional flag (page-1 header) and a hash of the text."""
    with pymupdf.open(path) as doc:
        pages = [page.get_text() for page in doc]
    first = pages[0] if pages else ""
    head = first[:2500].lower()
    return {
        "n_pages": len(pages),
        # Private meetings get an "official communiqué" in place of a verbatim record.
        "record_type": "communiqué" if "communiqué" in head else "verbatim",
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


def fetch_one(session: requests.Session, row: dict, refresh: bool) -> tuple[dict, bool]:
    """Downloads or re-checks one record.

    Returns:
        The updated manifest row and whether the network was used.
    """
    path = pdf_path(row["symbol"])
    row = {
        **row,
        "source_url": docs_url(row["symbol"]),
        "pdf_path": str(path.relative_to(PDF_DIR.parent)),
    }
    if path.exists() and not refresh:
        if any(k not in row for k in FACT_KEYS):  # PDF on disk, manifest facts missing/outdated
            row.update(pdf_facts(path), status="downloaded")
        return row, False

    try:
        content = download(session, row["symbol"])
    except requests.RequestException as e:
        print(f"  error {row['symbol']}: {e}", file=sys.stderr)
        return {**row, "status": "error", "error": str(e)[:300]}, True
    if content is None:
        return {**row, "status": "missing"}, True

    tmp = path.with_suffix(".pdf.tmp")
    tmp.write_bytes(content)
    facts = pdf_facts(tmp)
    if path.exists():
        if row.get("text_sha256") == facts["text_sha256"]:
            tmp.unlink()
            return {**row, **facts, "status": "downloaded", "checked_at": now()}, True
        # The text changed (correction / reissue / final version): keep the old file aside.
        OLD_PDF_DIR.mkdir(parents=True, exist_ok=True)
        old_hash = (row.get("text_sha256") or "unknown")[:12]
        shutil.move(path, OLD_PDF_DIR / f"{path.stem}__{old_hash}.pdf")
        print(f"  changed {row['symbol']}: {old_hash} -> {facts['text_sha256'][:12]}")
    tmp.replace(path)
    row.pop("error", None)
    return {
        **row,
        **facts,
        "status": "downloaded",
        "downloaded_at": now(),
        "checked_at": now(),
    }, True


def now() -> str:
    """Returns the current UTC time as an ISO string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
    """Downloads the selected records and merges them into meetings.jsonl."""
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

    manifest = {r["symbol"]: r for r in read_jsonl(MEETINGS)}
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    n_network = 0
    for i, fresh in enumerate(selected, 1):
        old = manifest.get(fresh["symbol"], {})
        refresh = args.refresh_provisional and old.get("provisional", False)
        row, hit = fetch_one(session, {**old, **fresh}, refresh)
        manifest[row["symbol"]] = row
        if hit:
            n_network += 1
            print(f"[{i}/{len(selected)}] {row['symbol']}: {row['status']}")
            time.sleep(DOWNLOAD_PAUSE_S)
        if hit and n_network % 20 == 0:  # checkpoint so an interrupted run keeps its progress
            write_jsonl(MEETINGS, sorted(manifest.values(), key=lambda r: natural_key(r["symbol"])))

    rows = sorted(manifest.values(), key=lambda r: natural_key(r["symbol"]))
    write_jsonl(MEETINGS, rows)
    status = {}
    for r in (manifest[s["symbol"]] for s in selected):
        status[r["status"]] = status.get(r["status"], 0) + 1
    print(f"network requests: {n_network}; selection status: {status}; manifest rows: {len(rows)}")
    print(f"-> {MEETINGS}")


if __name__ == "__main__":
    main()
