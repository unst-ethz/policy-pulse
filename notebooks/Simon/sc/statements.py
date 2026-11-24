"""Step 2: every statement in the meeting records, one row each (like the GA speeches.jsonl).

A statement is one speaker's turn, a run of the President's remarks, or the President's national
statement ("in my capacity as the representative of …"); see record.statements().

Group statements ("on behalf of the A3+") are flagged `collective`, from the text (an "on behalf
of <group>" near the start) or from the catalogue's speech index, which files them under the group.
The index lists a speaker once per meeting, so it is used only when the country speaks once.

    uv run python statements.py      # after paragraphs.py and catalog.py

Output: statements.jsonl (key `statement_id` = `<meeting>#s<seq>`).
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict

from common import CATALOG_SPEECHES, STATEMENTS, read_jsonl, write_jsonl
from countries import same_country
from record import load_records

ON_BEHALF = re.compile(
    r"\bon behalf of (?:the )?(?!my\b|our\b|its\b|their\b|the Government\b|the people\b|"
    r"the President\b|the Secretary-General\b)([A-Z][^,.;:()]{1,80})"
)
NOT_A_GROUP = re.compile(
    r"^(Government|Republic|Kingdom|State of|President|Prime Minister|Minister)"
)


def on_behalf_in_text(text: str) -> str | None:
    """'I have the honour to speak on behalf of the A3+, namely …' -> 'A3+'."""
    m = ON_BEHALF.search(text[:400])
    return m.group(1).strip() if m and not NOT_A_GROUP.match(m.group(1)) else None


def main() -> None:
    index = defaultdict(list)  # meeting -> speech index entries
    for s in read_jsonl(CATALOG_SPEECHES):
        index[s["meeting"]].append(s)

    rows = []
    for m, rec in load_records():
        sym = m["symbol"]
        turns_of = Counter(s["affiliation"] for s in rec["statements"] if s["role"] == "speaker")
        for s in rec["statements"]:
            group_text = on_behalf_in_text(s["text"]) if s["role"] == "speaker" else None
            group_index = None
            if s["role"] == "speaker" and s["affiliation"] and turns_of[s["affiliation"]] == 1:
                group_index = next(
                    (
                        e["on_behalf"]
                        for e in index[sym]
                        if e["on_behalf"]
                        and "Security Council" not in e["on_behalf"]
                        and same_country(e["affiliation"] or "", s["affiliation"])
                    ),
                    None,
                )
            rows.append(
                {
                    "statement_id": f"{sym}#s{s['seq']}",
                    "symbol": sym,
                    "seq": s["seq"],
                    "date": m["date"],
                    "year": m["year"],
                    "role": s["role"],  # speaker | presiding | national
                    "speaker": s["speaker"],
                    "affiliation": s["affiliation"],
                    "affiliation_source": s[
                        "affiliation_source"
                    ],  # heading | cover | national statement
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
                    "record_sha256": m.get("text_sha256"),
                    "provisional": m.get("provisional"),
                }
            )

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
