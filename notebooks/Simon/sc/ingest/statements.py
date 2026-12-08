"""Lists every statement in the meeting records, one document each, with its sentences.

A statement is one speaker's turn, a run of the President's remarks, or the President's national
statement (see record.statements()). A statement always counts for the country that gives it.
`speaker.on_behalf_of` is information only: the group the speaker may speak for, from the text
("on behalf of <group>" near the start) or from the catalogue's speech index (used only when the
country speaks once, as the index lists a speaker once per meeting). The rule is a guess, so each
tag is listed for review (issue `group_tag`).

The text is stored once, as `sentences` (splitter.py); the speaker label before the first
sentence is `speaker.label`. Later jobs write their own fields: links.py (`derived.links`,
`sentences[].mentions`), positions.py (`sentences[].stated_votes`), reason/train.py `predict`
(`sentences[].reason_score`). A statement whose text and splitter are unchanged keeps them; a
changed one is replaced whole, which clears them: a new text or splitter can move the sentence
indices that those fields point to.

The script also sets the fields of `meetings` that come from the record: `members` (ISO3, from
the cover page), `agenda_items` (the headings) and `n_statements`.

    uv run python -m sc.ingest.statements      # after paragraphs.py, catalog.py, countries.py

Output: `statements` (schema.Statement, `_id` = `<meeting>#s<seq>`), `meetings` (the fields above).
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict

from pymongo import UpdateOne

from sc.common import now, statement_id
from sc.db import (
    CATALOG_SPEECHES,
    MEETINGS,
    STATEMENTS,
    db,
    guard_delete,
    job_done,
    save,
)
from sc.ingest.countries import CountryTable, same_country
from sc.ingest.record import load_records
from sc.splitter import SPLITTER_VERSION, body_start, split_sentences

# Fields that decide whether the sentences (and the later jobs' fields on them) are still valid.
SENTENCE_KEYS = ("text_sha256", "splitter_version")

ON_BEHALF = re.compile(
    r"\bon behalf of (?!(?:the )?(?:my|our|its|their|Government|people|President|"
    r"Secretary-General)\b)(?:the )?([A-Z][^,.;:()]{1,80})"
)
# "… aligns itself with the statement delivered on behalf of the EU": another speaker's group.
OTHERS_STATEMENT = re.compile(r"statements? (?:to be )?(?:delivered|made|given)\s+$")
NOT_A_GROUP = re.compile(
    r"^(Government|Republic|Kingdom|State of|President|Prime Minister|Minister)"
)


def on_behalf_in_text(text: str, affiliation: str | None) -> str | None:
    """Returns the group in 'speak on behalf of the A3+, namely …' ('A3+'), or None.

    Not a group: the speaker's own country ("on behalf of France"), a government or office, and
    the group of a statement the speaker only aligns with.
    """
    head = text[:400]
    for m in ON_BEHALF.finditer(head):
        group = m.group(1).strip()
        own = affiliation and same_country(group, affiliation)
        if not (NOT_A_GROUP.match(group) or own or OTHERS_STATEMENT.search(head[: m.start()])):
            return group
    return None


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


def spoke_in_parts(spoke_in: str | None) -> tuple[str | None, str | None]:
    """Splits 'Korean; English text provided by the delegation' into language and note."""
    if not spoke_in:
        return None, None
    lang, _, note = re.sub(r"[;,]", ";", spoke_in, count=1).partition(";")
    return lang.strip(), note.strip() or None


def speaker_role(role: str, printed: str | None, kind: str, source: str | None = None) -> str:
    """Returns the data-layer plan's speaker role for a statement of the record.

    presiding -> chair; national -> member_state (with national_capacity). A speaker is a
    member_state or an observer by the kind of its affiliation in sc_country_names; a speaker
    without a country (UN officials, invited briefers) is a briefer. A name from the President's
    announcement (source `floor`) that the name table does not know stays a briefer.
    """
    if role == "presiding":
        return "chair"
    if role == "national":
        return "member_state"
    if kind == "observer":
        return "observer"
    if kind == "unknown" and source == "floor":
        return "briefer"
    return "member_state" if printed and kind in ("state", "unknown") else "briefer"


def statement_doc(s: dict, meeting: dict, speeches: list[dict], turns_of: Counter, table) -> dict:
    """Returns the statements document of one statement of the record (schema.Statement).

    Args:
        s: A statement from record.read_record().
        meeting: The meeting document.
        speeches: The speech-index entries of the meeting.
        turns_of: Number of speaker turns per country in the meeting.
        table: countries.CountryTable.
    """
    symbol, text = meeting["_id"], s["text"]
    group_text = on_behalf_in_text(text, s["affiliation"]) if s["role"] == "speaker" else None
    group_index = on_behalf_in_index(s, speeches, turns_of)
    printed, issues = s["affiliation"], []
    source = s["affiliation_source"]
    if source and (m := re.fullmatch(r"cover \(heading misspelt: (.+)\)", source)):
        source = "cover"
        issues.append({"code": "heading_misspelt", "detail": m.group(1)})
    iso, kind = table.iso(printed), table.kind(printed)
    if printed and not iso and kind in ("state", "unknown"):
        issues.append({"code": "affiliation_unmapped", "detail": printed})
    if source == "floor":  # the heading has no country; the President's announcement names it
        issues.append({"code": "affiliation_from_floor", "detail": printed})
    if s["role"] == "national" and not printed:  # the cover page named no President's country
        issues.append({"code": "national_without_country", "detail": None})
    if group_index or group_text:
        source_of = "index" if group_index else "text"
        issues.append({"code": "group_tag", "detail": f"{group_index or group_text} ({source_of})"})
    spoke_in, spoke_in_note = spoke_in_parts(s["spoke_in"])
    start = body_start(text, s["speaker"])
    spans = split_sentences(text, start)
    ods = meeting["sources"]["ods"]
    return {
        "_id": statement_id(symbol, s["seq"]),
        "source_dataset": "SC",
        "body": "SC",
        "session": None,
        "meeting": symbol,
        "date": meeting["date"],
        "seq": s["seq"],
        "speaker": {
            "name": s["speaker"],
            "label": text[:start].strip() or None,
            "affiliation": iso,
            "entity": printed if printed and not iso and kind != "state" else None,
            "affiliation_as_printed": printed,
            "affiliation_source": source.replace(" ", "_") if source else None,
            "role": speaker_role(s["role"], printed, kind, source),
            "national_capacity": s["role"] == "national",
            "function": None,
            "on_behalf_of": group_index or group_text,
            "on_behalf_of_source": "index" if group_index else "text" if group_text else None,
            "spoke_in": spoke_in,
            "spoke_in_note": spoke_in_note,
        },
        "agenda_item": s["agenda"],
        "speech_type": None,
        "position": {
            "page": s["first_page"],
            "paragraph": s["first_para"],
            "last_paragraph": s["last_para"],
        },  # fmt: skip
        "source": "ods",
        "provisional": ods.get("provisional"),
        "record_sha256": ods.get("text_sha256"),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "splitter_version": SPLITTER_VERSION,
        "n_words": sum(len(text[a:b].split()) for _, a, b in spans),
        "sentences": [{"text": text[a:b], "para": p} for p, a, b in spans],
        "issues": issues,
        "inserted_at": now(),
    }


def save_statements(docs: list[dict]) -> int:
    """Writes the statements; returns how many kept the later jobs' fields.

    A new statement, or one with a new text or splitter, is replaced whole, because its sentence
    indices can move. Otherwise only the fields of this script are set, so `derived` and the
    sentence fields of later jobs stay. Statements that the records no longer have are deleted.
    """
    stored = {d["_id"]: d for d in db()[STATEMENTS].find({"source_dataset": "SC"}, SENTENCE_KEYS)}
    ids = {d["_id"] for d in docs}
    # Stop before any write if many stored statements would go (paragraphs missing, a bad parse).
    guard_delete(STATEMENTS, len(set(stored) - ids), len(stored))
    same = [d for d in docs if all(stored.get(d["_id"], {}).get(k) == d[k] for k in SENTENCE_KEYS)]
    same_ids = {d["_id"] for d in same}
    save(STATEMENTS, [d for d in docs if d["_id"] not in same_ids], keep=("inserted_at",))
    ops = [
        UpdateOne({"_id": d["_id"]}, {"$set": {k: v for k, v in d.items()
                                                if k not in ("_id", "sentences", "inserted_at")}})
        for d in same
    ]  # fmt: skip
    if ops:
        db()[STATEMENTS].bulk_write(ops, ordered=False)
    db()[STATEMENTS].delete_many({"source_dataset": "SC", "_id": {"$nin": list(ids)}})
    return len(same)


def main() -> None:
    """Writes the statements and the record fields of the meetings, for all parsed meetings."""
    speeches = defaultdict(list)
    for s in db()[CATALOG_SPEECHES].find():
        speeches[s["meeting"]].append(s)
    table = CountryTable()

    docs, no_code, meeting_ops = [], Counter(), []
    for meeting, record in load_records():
        symbol = meeting["_id"]
        turns_of = Counter(s["affiliation"] for s in record["statements"] if s["role"] == "speaker")
        rows = [
            statement_doc(s, meeting, speeches[symbol], turns_of, table)
            for s in record["statements"]
        ]
        docs += rows
        members = [table.iso(m) for m in record["members"]]
        no_code.update(m for m, c in zip(record["members"], members) if not c)
        fields = {
            "members": sorted(c for c in members if c),
            "agenda_items": [{"number": None, "title": h} for h in record["headings"]],
            "n_statements": len(rows),
        }
        meeting_ops.append(UpdateOne({"_id": symbol}, {"$set": fields}))

    kept = save_statements(docs)
    db()[MEETINGS].bulk_write(meeting_ops, ordered=False)
    roles = Counter(d["speaker"]["role"] for d in docs)
    print(
        f"{len(docs)} statements from {len(meeting_ops)} records: "
        + ", ".join(f"{n} {k}" for k, n in roles.most_common())
        + f"; {sum(d['speaker']['on_behalf_of'] is not None for d in docs)} for a group"
        + f"; {kept} unchanged (kept the later jobs' fields)"
    )
    if no_code:
        print(f"Council members without ISO3 in sc_country_names: {dict(no_code)}")
    job_done("statements", statements=len(docs), meetings=len(meeting_ops))


if __name__ == "__main__":
    main()
