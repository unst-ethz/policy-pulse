"""Step 3: link statements to the vote events they were made about (the plan's "one row per link").

A statement in the block before or after a cluster of votes (record.attach_statements) is linked to
every event of that cluster. `link_scope` says how specific the link is (see the plan,
"Linking" 3): `single`, `amendment` or `procedural` for a cluster of one vote, `cluster` when the
block covers several votes and the speech may mean any of them. `mentions_event` = the speech names
that event's draft symbol or resolution number.

    uv run python links.py      # after count.py, statements.py and countries.py

Output:
- statement_links.jsonl  one row per (statement, event) link, key `link_id`
- links_review.csv       one row per (statement, block) for the manual check: fill `check`/`note`.
  Blocks about a draft vote (`draft_vote = yes`, the product and evaluation scope) come first;
  blocks about amendment or procedural votes only are scaffolding, checked last.
"""

from __future__ import annotations

import csv
import re
from collections import Counter

from common import (
    LINKS_REVIEW,
    STATEMENT_LINKS,
    STATEMENTS,
    VOTE_EVENTS,
    docs_url,
    read_jsonl,
    write_jsonl,
)
from countries import load_table
from record import load_records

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
    """Does the speech name this event's draft (S/2025/112) or resolution (resolution 2774)?"""
    nums = []
    if ev["draft"]:
        nums.append(re.escape(ev["draft"]))
    if ev["resolution"] and (m := re.search(r"S/RES/(\d+)", ev["resolution"])):
        nums.append(rf"resolution {m.group(1)}\b")
    return bool(nums) and bool(re.search("|".join(nums), text))


def main() -> None:
    stmts = {s["statement_id"]: s for s in read_jsonl(STATEMENTS)}
    events = {e["event_id"]: e for e in read_jsonl(VOTE_EVENTS)}
    codes = load_table()

    links, review = [], []
    for m, rec in load_records():
        sym = m["symbol"]
        ids = {id(ev): f"{sym}#{k}" for k, ev in enumerate(rec["events"], 1)}
        clusters: dict[int, list[dict]] = {}
        for ev in rec["events"]:
            clusters.setdefault(ev["cluster"], []).append(ev)
        for c, evs in clusters.items():
            cluster_events = [events[ids[id(ev)]] for ev in evs]
            blocks = (("before", evs[0]["before"]), ("after", evs[-1]["after"]))
            for block, block_stmts in blocks:
                for s in block_stmts:
                    st = stmts[f"{sym}#s{s['seq']}"]
                    code = codes.get(st["affiliation"]) if st["affiliation"] else None
                    for ev in cluster_events:
                        links.append(
                            {
                                "link_id": f"{ev['event_id']}~s{s['seq']}",
                                "statement_id": st["statement_id"],
                                "event_id": ev["event_id"],
                                "meeting": sym,
                                "date": m["date"],
                                "year": m["year"],
                                "statement_type": block,  # before | after the vote
                                "link_scope": SINGLE_SCOPE.get(ev["event_type"], "unclear")
                                if len(evs) == 1
                                else "cluster",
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
                            "meeting": sym,
                            "url": docs_url(sym),
                            "block": block,
                            "draft_vote": "yes"
                            if any(e["event_type"] == "draft" for e in cluster_events)
                            else "no",
                            "event_types": ", ".join(
                                sorted({e["event_type"] for e in cluster_events})
                            ),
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
