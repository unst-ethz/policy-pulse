"""Lists every statement in the meeting records, one row each.

A statement is one speaker's turn, a run of the President's remarks, or the President's national
statement (see record.statements()). A statement for a group ("on behalf of the A3+") is flagged
`collective`. The group comes from the text ("on behalf of <group>" near the start) or from the
catalogue's speech index. The index lists a speaker once per meeting, so it is used only when the
country speaks once.

    uv run python -m sc.ingest.statements      # after paragraphs.py and catalog.py

Output: statements.jsonl (key `statement_id` = `<meeting>#s<seq>`).
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict

from sc.common import CATALOG_SPEECHES, STATEMENTS, read_jsonl, write_jsonl
from sc.ingest.countries import same_country
from sc.ingest.record import load_records

ON_BEHALF = re.compile(
    r"\bon behalf of (?:the )?(?!my\b|our\b|its\b|their\b|the Government\b|the people\b|"
    r"the President\b|the Secretary-General\b)([A-Z][^,.;:()]{1,80})"
)
NOT_A_GROUP = re.compile(
    r"^(Government|Republic|Kingdom|State of|President|Prime Minister|Minister)"
)


def on_behalf_in_text(text: str) -> str | None:
    """Returns the group in 'speak on behalf of the A3+, namely …' ('A3+'), or None."""
    m = ON_BEHALF.search(text[:400])
    return m.group(1).strip() if m and not NOT_A_GROUP.match(m.group(1)) else None


def on_behalf_in_index(statement: dict, speeches: list[dict], turns_of: Counter) -> str | None:
    """Returns the group that the speech index lists for this speaker, or None.

    Args:
        statement: A statement of a meeting record.
        speeches: The speech-index entries of the same meeting.
        turns_of: Number of speaker turns per country in the meeting.
    """
    country = statement["affiliation"]
    if statement["role"] != "speaker" or not country or turns_of[country] != 1:
        return None
    return next(
        (
            e["on_behalf"]
            for e in speeches
            if e["on_behalf"]
            and "Security Council" not in e["on_behalf"]
            and same_country(e["affiliation"] or "", country)
        ),
        None,
    )


def statement_rows(meeting: dict, record: dict, speeches: list[dict]) -> list[dict]:
    """Returns the statements.jsonl rows of one meeting.

    Args:
        meeting: The meeting row from meetings.jsonl.
        record: The result of record.read_record() for the meeting.
        speeches: The speech-index entries of the meeting.
    """
    symbol = meeting["symbol"]
    turns_of = Counter(s["affiliation"] for s in record["statements"] if s["role"] == "speaker")
    rows = []
    for s in record["statements"]:
        group_text = on_behalf_in_text(s["text"]) if s["role"] == "speaker" else None
        group_index = on_behalf_in_index(s, speeches, turns_of)
        rows.append(
            {
                "statement_id": f"{symbol}#s{s['seq']}",
                "symbol": symbol,
                "seq": s["seq"],
                "date": meeting["date"],
                "year": meeting["year"],
                "role": s["role"],  # speaker | presiding | national
                "speaker": s["speaker"],
                "affiliation": s["affiliation"],
                "affiliation_source": s["affiliation_source"],  # heading | cover | national
                "member": s["member"],
                "spoke_in": s["spoke_in"],
                "collective": bool(group_text or group_index),
                "on_behalf": group_index or group_text,
                "on_behalf_source": "index" if group_index else "text" if group_text else None,
                "agenda": s["agenda"],
                "first_para": s["first_para"],
                "last_para": s["last_para"],
                "n_paragraphs": s["n_paragraphs"],
                "n_chars": len(s["text"]),
                "text": s["text"],
                "text_sha256": hashlib.sha256(s["text"].encode("utf-8")).hexdigest(),
                "record_sha256": meeting.get("text_sha256"),
                "provisional": meeting.get("provisional"),
            }
        )
    return rows


def main() -> None:
    """Writes statements.jsonl for all parsed meetings."""
    speeches = defaultdict(list)
    for s in read_jsonl(CATALOG_SPEECHES):
        speeches[s["meeting"]].append(s)

    rows = []
    for meeting, record in load_records():
        rows += statement_rows(meeting, record, speeches[meeting["symbol"]])

    write_jsonl(STATEMENTS, rows)
    roles = Counter(r["role"] for r in rows)
    print(
        f"{len(rows)} statements from {len({r['symbol'] for r in rows})} records: "
        + ", ".join(f"{n} {k}" for k, n in roles.most_common())
        + f"; {sum(r['collective'] for r in rows)} collective"
    )
    print(f"-> {STATEMENTS}")


if __name__ == "__main__":
    main()
