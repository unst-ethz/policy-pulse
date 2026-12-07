"""Links each statement to the vote events it was made about.

A statement in the block before or after a cluster of votes (record.attach_statements) is linked
to every event of that cluster. `scope` is `single` for a cluster of one vote and `cluster` when
the block covers several votes and the speech may mean any of them (the event type is in the vote
event). The links go into the statement: `derived.links` (the plan's Link, plus `vote_event_id`,
`timing` and `scope`). The script also writes `sentences[].mentions`: the draft and resolution
symbols that a sentence names.

    uv run python -m sc.ingest.links      # after count.py and statements.py

Output:
- `statements`           `derived.links`, `derived.links_at`, `sentences[].mentions` (only these)
- links_review.csv       one row per (statement, block) for the manual check (`check`, `note`).
  Blocks about a draft vote come first; blocks about amendments or procedure only come last.
"""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from collections import Counter, defaultdict

from pymongo import UpdateOne

from sc.common import LINKS_REVIEW, docs_url, now, statement_id, vote_event_id
from sc.db import MEETINGS, STATEMENTS, VOTE_EVENTS, clear, db, job_done
from sc.ingest.record import load_records

REVIEW_FIELDS = [
    "meeting",
    "url",
    "block",
    "draft_vote",
    "event_types",
    "events",
    "statement_id",
    "affiliation",
    "iso_code",
    "member",
    "on_behalf_of",
    "first_para",
    "excerpt",
    "check",
    "note",
]
DRAFT = re.compile(r"\bS/\d{4}/\d+(?:/Rev\.\d+)?(?![\d/])")
RESOLUTION = re.compile(r"\b[Rr]esolution (\d{1,4})(?: \((\d{4})\))?(?!\d)")


def mentions_in(sentence: str) -> list[str]:
    """Returns the draft and resolution symbols a sentence names, in order, without repeats.

    'resolution 2774 (2025)' gives 'S/RES/2774(2025)'; without the year, 'S/RES/2774'.
    """
    found = [(m.start(), m.group()) for m in DRAFT.finditer(sentence)]
    found += [
        (m.start(), f"S/RES/{m.group(1)}" + (f"({m.group(2)})" if m.group(2) else ""))
        for m in RESOLUTION.finditer(sentence)
    ]
    return list(dict.fromkeys(sym for _, sym in sorted(found)))


def meeting_links(symbol: str, record: dict, events: dict) -> dict[str, list[tuple[str, dict]]]:
    """Returns the links of one meeting: statement id -> [(block, Link)].

    Args:
        symbol: The meeting.
        record: The result of record.read_record() for the meeting.
        events: The vote_events documents by `_id`.
    """
    ids = {id(ev): vote_event_id(symbol, k) for k, ev in enumerate(record["events"], 1)}
    clusters: dict[int, list[dict]] = {}
    for ev in record["events"]:
        clusters.setdefault(ev["cluster"], []).append(ev)

    out: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for evs in clusters.values():
        cluster_events = [events[ids[id(ev)]] for ev in evs]
        blocks = (("before", evs[0]["before"]), ("after", evs[-1]["after"]))
        for block, block_stmts in blocks:
            for s in block_stmts:
                for ev in cluster_events:
                    link = {
                        "symbol": ev["draft"],
                        "kind": "draft",
                        "resolution": ev["resolution"],
                        "vote_event_id": ev["_id"],
                        "timing": f"{block}_vote",
                        "scope": "single" if len(evs) == 1 else "cluster",
                        "method": "vote_adjacent",
                        "score": None,
                    }
                    out[statement_id(symbol, s["seq"])].append((block, link))
    return out


def review_rows(st: dict, members: set, block: str, cluster_events: list[dict]) -> dict:
    """Returns the links_review row of one statement and one block."""
    sp = st["speaker"]
    excerpt = " ".join([sp["label"] or ""] + [x["text"] for x in st["sentences"][:3]])
    return {
        "meeting": st["meeting"],
        "url": docs_url(st["meeting"]),
        "block": block,
        "draft_vote": "yes" if any(e["event_type"] == "draft" for e in cluster_events) else "no",
        "event_types": ", ".join(sorted({e["event_type"] for e in cluster_events})),
        "events": "; ".join(
            f"{e['_id']} {e['event_type']} {e['draft'] or ''}".strip() for e in cluster_events
        ),
        "statement_id": st["_id"],
        "affiliation": sp["affiliation_as_printed"],
        "iso_code": sp["affiliation"] or "",
        "member": sp["affiliation"] in members,
        "on_behalf_of": sp["on_behalf_of"] or "",
        "first_para": st["position"]["paragraph"],
        "excerpt": excerpt.strip()[:200].replace("\n", " "),
        "check": "",
        "note": "",
    }


def stale_ids(symbol: str, record: dict, events: dict, stored_sha: dict) -> list[str]:
    """Returns the ids whose stored document is not the one this parse gives.

    The ids are positional (`#s7`, `#v2`). If paragraphs.py ran after statements.py or count.py,
    `#s7` of this parse can be another speaker than the stored `#s7`: a link written by id would
    then go to the wrong statement.
    """
    out = []
    for s in record["statements"]:
        sid = statement_id(symbol, s["seq"])
        if stored_sha.get(sid) != hashlib.sha256(s["text"].encode("utf-8")).hexdigest():
            out.append(sid)
    for k, ev in enumerate(record["events"], 1):
        stored = events.get(vote_event_id(symbol, k))
        if stored is None or (stored["draft"], stored["position"]["paragraph"]) != (
            ev["draft"],
            ev["first_para"],
        ):
            out.append(vote_event_id(symbol, k))
    return out


def main() -> None:
    """Writes the links and mentions into the statements, and links_review.csv."""
    events = {e["_id"]: e for e in db()[VOTE_EVENTS].find()}
    members = {m["_id"]: set(m.get("members", [])) for m in db()[MEETINGS].find({}, ["members"])}
    sc = {"source_dataset": "SC"}
    stored_sha = {d["_id"]: d["text_sha256"] for d in db()[STATEMENTS].find(sc, ["text_sha256"])}
    links: dict[str, list[tuple[str, dict]]] = {}
    stale = []
    for meeting, record in load_records():
        stale += stale_ids(meeting["_id"], record, events, stored_sha)
        links |= meeting_links(meeting["_id"], record, events)
    if stale:
        sys.exit(
            f"STOP: {len(stale)} stored statements or vote events differ from the parsed records "
            f"(e.g. {stale[:5]}). Run count.py and statements.py after paragraphs.py, then "
            "links.py."
        )

    at, review, ops = now(), [], []
    fields = ["meeting", "speaker", "position", "sentences.text"]
    for st in db()[STATEMENTS].find({"source_dataset": "SC"}, fields):
        update = {
            f"sentences.{k}.mentions": found
            for k, sent in enumerate(st["sentences"])
            if (found := mentions_in(sent["text"]))
        }
        if st["_id"] in links:
            update |= {"derived.links": [lk for _, lk in links[st["_id"]]], "derived.links_at": at}
            by_block: dict[str, list[dict]] = defaultdict(list)
            for block, lk in links[st["_id"]]:
                by_block[block].append(events[lk["vote_event_id"]])
            review += [review_rows(st, members[st["meeting"]], b, evs)
                       for b, evs in by_block.items()]  # fmt: skip
        if update:
            ops.append(UpdateOne({"_id": st["_id"]}, {"$set": update}))

    clear(["derived.links", "derived.links_at", "sentences.$[].mentions"])
    if ops:
        db()[STATEMENTS].bulk_write(ops, ordered=False)
    review.sort(key=lambda r: r["draft_vote"] != "yes")  # stable: record order within each part
    with LINKS_REVIEW.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        w.writerows(review)
    scope = Counter(lk["scope"] for ls in links.values() for _, lk in ls)
    print(
        f"{scope.total()} links in {len(links)} statements ({len(review)} statement-block pairs "
        f"to review, {sum(r['draft_vote'] == 'yes' for r in review)} about a draft vote): "
        + ", ".join(f"{n} {k}" for k, n in scope.most_common())
    )
    print(f"-> {LINKS_REVIEW}")
    job_done("links", links=scope.total(), statements=len(links))


if __name__ == "__main__":
    main()
