"""Structured data from the UN library catalogue (MARC API) for the Council's years.

Three record types, found by their catalogue type code (field 089 $b) and restricted to the Council
(symbol series `S/`):

| Type | Code | What we take |
|---|---|---|
| drafts and amendments | B02 | sponsors, linked meeting(s) and resolution, outcome, veto |
| voting data | B23 | country-by-country vote, totals, linked meeting and draft |
| speech index | B22 | who spoke at which meeting (no text, no order) |

Drafts and voting data need the full record (one request each, cached in `sc_marc_records`); the
speech index is read from the brief search result alone.

    uv run python -m sc.ingest.catalog               # years 80 81
    uv run python -m sc.ingest.catalog --refresh     # re-download full records already cached

Output: `sc_catalog_drafts`, `sc_catalog_votes`, `sc_catalog_speeches` (see SOURCES.md), `_id` =
the record's `undl_id`, plus `council_year` (the year of the search; a run replaces only its
years). These are caches of the source: they keep the names of the Library's dataset
and of MARC (`ms_code`, `ms_vote`, `permanent_member`, `description`, `agenda`, `updated`).
"""

from __future__ import annotations

import argparse
import re
import time
from datetime import datetime
from email.utils import parsedate_to_datetime

from sc.common import natural_key, ods_symbol
from sc.db import (
    CATALOG_DRAFTS,
    CATALOG_SPEECHES,
    CATALOG_VOTES,
    MARC_RECORDS,
    db,
    job_done,
    save,
)
from sc.ingest.marc import MARC_BIBS, make_session, marc_search

PAUSE_S = 0.5


def full_record(session, undl_id: str, refresh: bool) -> dict:
    """Returns the full MARC record as {tag: [field, …]}, from the cache if possible."""
    if not refresh and (rec := db()[MARC_RECORDS].find_one({"_id": undl_id})):
        return rec
    resp = session.get(f"{MARC_BIBS}/{undl_id}", timeout=60)
    resp.raise_for_status()
    rec = resp.json()
    rec = {**rec.get("data", rec), "_id": undl_id}
    save(MARC_RECORDS, [rec])
    time.sleep(PAUSE_S)
    return rec


def subfields(rec: dict, tag: str, code: str) -> list[str]:
    """Returns the values of subfield `code` in every `tag` field of a MARC record."""
    return [
        s["value"].strip()
        for f in rec.get(tag, [])
        if isinstance(f, dict)
        for s in f.get("subfields", [])
        if s["code"] == code
    ]


def first(rec: dict, tag: str, code: str) -> str | None:
    """Returns the first value of subfield `code` in field `tag`, or None."""
    vals = subfields(rec, tag, code)
    return vals[0] if vals else None


def updated(rec: dict) -> datetime | None:
    """Returns the MARC `updated` time ('Tue, 25 Nov 2025 14:31:14 GMT')."""
    raw = rec.get("updated")
    return parsedate_to_datetime(raw) if raw else None


def clean(symbol: str) -> str:
    """Removes the space in 'S/RES/2774 (2025)' and puts meeting symbols in their ODS form.

    Also removes a closing bracket too many ('S/PV.10023(Resumption1))' in the speech index).
    """
    s = re.sub(r"\s+(?=\()", "", symbol.strip())
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1]
    return ods_symbol(s)


def draft_row(rec: dict) -> dict:
    """Returns a catalog_drafts row from the full MARC record of a draft or amendment."""
    title = " ".join(subfields(rec, "245", "a"))
    linked = [clean(s) for s in subfields(rec, "993", "a")]
    amends = re.search(r"draft resolution contained in document (S/\d{4}/\d+)", title)
    return {
        "_id": str(rec["_id"]),
        "draft": clean(first(rec, "191", "a")),
        "date": first(rec, "269", "a"),
        "event_type": "amendment" if title.lower().startswith("amendment") else "draft",
        "amended_draft": amends.group(1) if amends else None,
        "description": first(rec, "239", "a"),
        "sponsors": subfields(rec, "710", "a"),
        "meetings": [s for s in linked if s.startswith("S/PV.")],
        "resolution": next((s for s in linked if s.startswith("S/RES/")), None),
        "vetoed": "Veto" in subfields(rec, "089", "a"),
        "outcome_note": first(rec, "515", "a"),
        "agenda": first(rec, "991", "c"),
        "updated": updated(rec),
    }


def vote_row(rec: dict) -> dict:
    """Returns a catalog_votes row from the full MARC record of voting data."""
    codes = {"yes": "b", "no": "c", "abstentions": "d", "non_voting": "e", "ms": "f"}
    totals = {k: first(rec, "996", c) for k, c in codes.items()}
    resolution = first(rec, "791", "a")
    return {
        "_id": str(rec["_id"]),
        "resolution": clean(resolution) if resolution else None,  # empty for failed drafts
        "draft": clean(first(rec, "993", "a")) if first(rec, "993", "a") else None,
        "meeting": clean(first(rec, "952", "a")) if first(rec, "952", "a") else None,
        "date": first(rec, "992", "a"),
        "description": " ".join(subfields(rec, "245", "a")) or None,  # SC dataset `description`
        "agenda": first(rec, "991", "c"),  # SC dataset `agenda`
        "modality": first(rec, "590", "a"),  # "Vote", "Veto", "Without a vote", …
        "vote_note": first(rec, "996", "a"),
        **{f"total_{k}": int(v) if v and v.isdigit() else None for k, v in totals.items()},
        # 967: $b P(ermanent)/R(otating), $c ISO3, $d vote, $e name (upper case)
        "votes": [
            {
                "ms_code": f.get("c"),
                "ms_name": f.get("e"),
                "ms_vote": f.get("d"),
                "permanent_member": f.get("b") == "P",
            }  # fmt: skip
            for f in (
                {s["code"]: s["value"] for s in fld.get("subfields", [])}
                for fld in rec.get("967", [])
            )
        ],
        "updated": updated(rec),
    }


def brackets(title: str) -> tuple[str, list[str]]:
    """Splits a title into its name and its top-level brackets.

    'Name  (Iran (Islamic Republic of)) (Group X)' gives
    ('Name', ['Iran (Islamic Republic of)', 'Group X']).
    """
    head, groups, depth, cur = "", [], 0, ""
    for ch in title:
        if ch == "(":
            depth += 1
            if depth == 1:
                continue
        elif ch == ")":
            depth -= 1
            if depth == 0:
                groups.append(cur.strip())
                cur = ""
                continue
        if depth:
            cur += ch
        elif not groups:
            head += ch
    return head.strip(), groups


def speech_row(brief: dict) -> dict:
    """Returns a catalog_speeches row from a title 'Speaker  (Country) (Group or office)'."""
    speaker, groups = brackets(brief["title"])
    return {
        "_id": str(brief["_id"]),
        "meeting": clean(brief["symbol"]),
        "date": brief["date"],
        "speaker": speaker,
        "affiliation": groups[0] if groups else None,  # country or organisation
        "on_behalf": groups[1] if len(groups) > 1 else None,  # group spoken for, or an office
        "agendas": brief.get("agendas") or [],
    }


def main() -> None:
    """Downloads the catalogue records and writes the three catalogue collections."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--years", type=int, nargs="+", default=[80, 81])
    p.add_argument("--refresh", action="store_true", help="re-download cached full records")
    args = p.parse_args()

    session = make_session()
    drafts, votes, speeches = [], [], []
    for y in args.years:
        found = {
            "drafts": marc_search(session, f"089__b:B02 AND 191__b:S/ AND 191__c:{y}"),
            "votes": marc_search(session, f"089__b:B23 AND 791__b:S/ AND 791__c:{y}"),
            "speeches": marc_search(session, f"089__b:B22 AND 791__b:S/ AND 791__c:{y}"),
        }
        print(f"year {y}: " + ", ".join(f"{len(v)} {k}" for k, v in found.items()))
        year = {"council_year": y}  # the year of the search, so a run replaces its years only
        drafts += [
            {**draft_row(full_record(session, str(b["_id"]), args.refresh)), **year}
            for b in found["drafts"]
        ]
        votes += [
            {**vote_row(full_record(session, str(b["_id"]), args.refresh)), **year}
            for b in found["votes"]
        ]
        speeches += [{**speech_row(b), **year} for b in found["speeches"]]
    # Rows of the searched years that the catalogue no longer lists are deleted; other years stay.
    # save() stops if that would delete many rows (an empty or failed search).
    scope = {"council_year": {"$in": args.years}}
    save(CATALOG_DRAFTS, sorted(drafts, key=lambda r: natural_key(r["draft"])), scope=scope)
    save(CATALOG_VOTES, sorted(votes, key=lambda r: (r["date"] or "", r["_id"])), scope=scope)
    speeches.sort(key=lambda r: (natural_key(r["meeting"]), r["speaker"]))
    save(CATALOG_SPEECHES, speeches, scope=scope)
    print(f"{len(drafts)} drafts, {len(votes)} voting records, {len(speeches)} speech entries")
    job_done("catalog", years=args.years, drafts=len(drafts), votes=len(votes),
             speeches=len(speeches))  # fmt: skip


if __name__ == "__main__":
    main()
