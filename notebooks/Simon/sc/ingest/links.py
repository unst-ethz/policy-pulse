"""Links each statement to the vote events it was made about.

A statement in the block before or after a cluster of votes (record.attach_statements) is linked
to every event of that cluster. `link_scope` says how specific the link is: `single`, `amendment`
or `procedural` for a cluster of one vote, `cluster` when the block covers several votes and the
speech may mean any of them. `mentions_event` is true when the speech names the draft symbol or
the resolution number of the event.

    uv run python -m sc.ingest.links      # after count.py, statements.py and countries.py

Output:
- statement_links.jsonl  one row per (statement, event) link, key `link_id`
- links_review.csv       one row per (statement, block) for the manual check (`check`, `note`).
  Blocks about a draft vote come first; blocks about amendments or procedure only come last.
"""

from __future__ import annotations

import csv
import re
from collections import Counter

from sc.common import (
    LINKS_REVIEW,
    STATEMENT_LINKS,
    STATEMENTS,
    VOTE_EVENTS,
    docs_url,
    read_jsonl,
    resolution_number,
    write_jsonl,
)
from sc.ingest.countries import load_table
from sc.ingest.record import load_records

SINGLE_SCOPE = {"draft": "single", "amendment": "amendment", "procedural": "procedural"}
REVIEW_FIELDS = [
    "meeting",
    "url",
    "block",
    "draft_vote",
    "event_types",
    "events",
    "statement_id",
    "affiliation",
    "ms_code",
    "member",
    "collective",
    "first_para",
    "excerpt",
    "check",
    "note",
]


def mentions(text: str, ev: dict) -> bool:
    """Tells whether the text names the draft (S/2025/112) or resolution (2774) of the event."""
    names = []
    if ev["draft"]:
        names.append(re.escape(ev["draft"]))
    if number := resolution_number(ev["resolution"]):
        names.append(rf"resolution {number}\b")
    return bool(names) and bool(re.search("|".join(names), text))


def link_rows(
    meeting: dict, record: dict, stmts: dict, events: dict, codes: dict
) -> tuple[list[dict], list[dict]]:
    """Returns the statement_links rows and the links_review rows of one meeting.

    Args:
        meeting: The meeting row from meetings.jsonl.
        record: The result of record.read_record() for the meeting.
        stmts: The statements.jsonl rows by `statement_id`.
        events: The vote_events.jsonl rows by `event_id`.
        codes: Country name to ISO3 (countries.load_table()).
    """
    symbol = meeting["symbol"]
    ids = {id(ev): f"{symbol}#{k}" for k, ev in enumerate(record["events"], 1)}
    clusters: dict[int, list[dict]] = {}
    for ev in record["events"]:
        clusters.setdefault(ev["cluster"], []).append(ev)

    links, review = [], []
    for evs in clusters.values():
        cluster_events = [events[ids[id(ev)]] for ev in evs]
        blocks = (("before", evs[0]["before"]), ("after", evs[-1]["after"]))
        for block, block_stmts in blocks:
            for s in block_stmts:
                st = stmts[f"{symbol}#s{s['seq']}"]
                code = codes.get(st["affiliation"]) if st["affiliation"] else None
                for ev in cluster_events:
                    scope = (
                        SINGLE_SCOPE.get(ev["event_type"], "unclear")
                        if len(evs) == 1
                        else "cluster"
                    )
                    links.append(
                        {
                            "link_id": f"{ev['event_id']}~s{s['seq']}",
                            "statement_id": st["statement_id"],
                            "event_id": ev["event_id"],
                            "meeting": symbol,
                            "date": meeting["date"],
                            "year": meeting["year"],
                            "statement_type": block,  # before | after the vote
                            "link_scope": scope,
                            "cluster": ev["cluster"],
                            "cluster_size": len(evs),
                            "event_type": ev["event_type"],
                            "draft": ev["draft"],
                            "resolution": ev["resolution"],
                            "mentions_event": mentions(st["text"], ev),
                            "role": st["role"],  # speaker | national
                            "affiliation": st["affiliation"],
                            "ms_code": code,
                            "member": st["member"],
                            "collective": st["collective"],
                            "on_behalf": st["on_behalf"],
                            "source": "record",
                            "provisional": st["provisional"],
                            "record_sha256": st["record_sha256"],
                            "link_method": "record_structure",
                        }
                    )
                review.append(
                    {
                        "meeting": symbol,
                        "url": docs_url(symbol),
                        "block": block,
                        "draft_vote": "yes"
                        if any(e["event_type"] == "draft" for e in cluster_events)
                        else "no",
                        "event_types": ", ".join(sorted({e["event_type"] for e in cluster_events})),
                        "events": "; ".join(
                            f"{e['event_id']} {e['event_type']} {e['draft'] or ''}".strip()
                            for e in cluster_events
                        ),
                        "statement_id": st["statement_id"],
                        "affiliation": st["affiliation"],
                        "ms_code": code or "",
                        "member": st["member"],
                        "collective": st["collective"],
                        "first_para": st["first_para"],
                        "excerpt": st["text"][:200].replace("\n", " "),
                        "check": "",
                        "note": "",
                    }
                )
    return links, review


def main() -> None:
    """Writes statement_links.jsonl and links_review.csv for all parsed meetings."""
    stmts = {s["statement_id"]: s for s in read_jsonl(STATEMENTS)}
    events = {e["event_id"]: e for e in read_jsonl(VOTE_EVENTS)}
    codes = load_table()

    links, review = [], []
    for meeting, record in load_records():
        meeting_links, meeting_review = link_rows(meeting, record, stmts, events, codes)
        links += meeting_links
        review += meeting_review

    write_jsonl(STATEMENT_LINKS, links)
    review.sort(key=lambda r: r["draft_vote"] != "yes")  # stable: record order within each part
    with LINKS_REVIEW.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        w.writerows(review)
    scope = Counter(r["link_scope"] for r in links)
    no_code = {r["affiliation"] for r in links if r["affiliation"] and not r["ms_code"]}
    print(
        f"{len(links)} links ({len(review)} statement-block pairs to review, "
        f"{sum(r['draft_vote'] == 'yes' for r in review)} about a draft vote): "
        + ", ".join(f"{n} {k}" for k, n in scope.most_common())
    )
    if no_code:
        print(f"no ISO3 code yet (country_names.csv): {sorted(no_code)}")
    print(f"-> {STATEMENT_LINKS}\n-> {LINKS_REVIEW}")


if __name__ == "__main__":
    main()
