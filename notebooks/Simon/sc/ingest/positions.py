"""Finds the position a delegation states about its vote and checks it against the record.

This is a check, not a data source. The vote of a country always comes from the roll call or the
catalogue (event_votes). A stated position that matches the recorded vote confirms the statement
cut, the country and the vote link; a `differs` is almost always a bug. The cue sentence ("we
abstained because …") also points to the reason.

For each link of a Council member's own statement (no group statements, no non-members), a
sentence is matched against cues whose subject is the speaker's side ("we", "my delegation", the
country's name). The cue list, its exceptions and the cases are in RULES.md (stated position) and
PECULIARITIES.md (4.9 to 4.13).

`consistency` is `consistent`, `differs`, `no position stated`, `ambiguous` or `not comparable`.
Every `differs`, `ambiguous` and conflict goes to positions_review.md.

    uv run python -m sc.ingest.positions      # after links.py

Output: statement_positions.jsonl (key `link_id`), positions_review.md.
"""

from __future__ import annotations

import re
from collections import Counter

from sc.common import (
    EVENT_VOTES,
    POSITIONS_REVIEW,
    STATEMENT_LINKS,
    STATEMENT_POSITIONS,
    STATEMENTS,
    VOTE_EVENTS,
    read_jsonl,
    resolution_number,
    write_jsonl,
)
from sc.splitter import sentence_texts

# What a position verb must be about: "it", or "the/this … draft resolution/resolution/text/…".
OBJ = (
    r"(?:it\b|(?:the|this|that|today[’']s)(?:\s+[\w’'-]+){0,4}?\s+"
    r"(?:draft resolution|resolution|draft|text|amendments?|proposal))"
)
NEG = (
    r"(?:did not|could not|cannot|can ?not|was unable to|were unable to|is unable to|"
    r"are unable to|will not|would not|are not able to)"
)
OWN_VOTE = r"(?:voted|will vote|shall vote|decided to vote|intend to vote|have voted|has voted)"
CUES = [  # (position, verb phrase) — checked in this order, first match wins per sentence
    ("notY", rf"{NEG} (?:vote in favou?r of|vote for|support) {OBJ}|{NEG} vote in favou?r\b"),
    ("A", r"abstain(?:ed|s)?"),  # "abstained", "had to abstain", "will abstain"
    ("N", rf"{OWN_VOTE} against|(?:will oppose|opposed|oppose) {OBJ}"),
    ("Y", rf"{OWN_VOTE} (?:in favou?r|for|yes|in support)"),
    ("Y", rf"(?:supported|will support) {OBJ}"),
]
# Other shapes: "Denmark's vote in favour", "our abstention", "By voting in favour …, we …".
POSSESSIVE = {
    "vote in favour": "Y",
    "vote in favor": "Y",
    "positive vote": "Y",
    "vote against": "N",
    "negative vote": "N",
    "abstention": "A",
}
BY_VOTING = re.compile(r"\bBy voting (in favou?r|against)\b", re.I)
# A cue whose direct object is another document: "voted in favour of resolution 2797 (2025)".
DIRECT_OBJECT = re.compile(
    r"^\s*(?:of\s+)?(?:the\s+)?(?:draft\s+)?(?:resolution\s+(\d{4})|(S/\d{4}/\d+))"
)
# Words between subject and verb that mean someone else is voting ("colleagues who voted").
OTHER_ACTOR = (
    r"\b(?:who|which|those|colleagues|countries|members|others|they|delegations)\b|[’']s\b"
)
GAP = rf"(?:(?!{OTHER_ACTOR})[^.;:]){{0,80}}?"
INTENDED = re.compile(r"\b(will|shall|intend|going to|are ready to)\b", re.I)
NOT_ABOUT_DRAFT = re.compile(r"amendment", re.I)
ONE_AMENDMENT = re.compile(r"\bamendment\b", re.I)  # singular: "amendments" doesn't match
ABOUT_PROCEDURE = re.compile(r"proposal|procedural|adjourn|motion|postpone", re.I)
CONSISTENT = {"Y": {"Y"}, "N": {"N"}, "A": {"A"}, "notY": {"N", "A"}}


def own_names(affiliation: str) -> str:
    """Returns a regex alternation of the country's own name and its short forms."""
    names = {
        affiliation,
        re.sub(r" of America$| of Great Britain and Northern Ireland$", "", affiliation),
    }
    if affiliation.startswith("Russian"):
        names.add("Russia")
    if affiliation.startswith("United States"):
        names |= {"the United States", "the US"}
    if affiliation.startswith("United Kingdom"):
        names |= {"the United Kingdom", "the UK"}
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))


def subject_pattern(affiliation: str) -> str:
    """Returns a regex for the speaker's side: 'we', 'my delegation', … or the country's name."""
    return (
        rf"\b(?:we|I|my (?:delegation|country|Government)|our (?:delegation|country|Government)|"
        rf"{own_names(affiliation)})\b"
    )


def cues_in(
    text: str,
    affiliation: str,
    link: dict,
    other_refs: set,
    n_amendments: int = 1,
    speaker: str | None = None,
) -> list[dict]:
    """Finds the position cues in a statement for one link.

    Args:
        text: The statement text.
        affiliation: The country of the speaker.
        link: The statement_links row.
        other_refs: Draft symbols and resolution numbers of the meeting's other votes.
        n_amendments: Number of amendments voted in the cluster of the link.
        speaker: The speaker heading, removed from the first sentence.
    """
    subject = subject_pattern(affiliation)
    own = {
        link["draft"],
        resolution_number(link["resolution"]),
    }
    possessive = rf"(?:\bour|\b(?:{own_names(affiliation)})[’']s)\s+({'|'.join(POSSESSIVE)})"
    found = []
    for sent in sentence_texts(text, speaker):
        if not about_event(sent, link, own, other_refs):
            continue
        hit = None
        for position, verb in CUES:
            m = re.search(rf"{subject}{GAP}\b(?:{verb})", sent, re.I)
            if m and not other_document(sent[m.end() :], own):
                hit = (position, m.group(0))
                break
        if not hit and (m := re.search(possessive, sent, re.I)):
            hit = (POSSESSIVE[m.group(1).lower()], m.group(0))
        if not hit and (m := BY_VOTING.search(sent)) and re.search(subject, sent[m.end() :], re.I):
            hit = ("Y" if m.group(1).lower().startswith("in") else "N", m.group(0))
        if hit:
            found.append(
                {
                    "position": hit[0],
                    "cue": sent.strip(),
                    "intended": bool(INTENDED.search(hit[1])),
                    "ambiguous": ambiguous(sent, link, own, n_amendments),
                    "foreign_ref": bool(refs_in(sent) - own),
                }
            )
    return found


def other_document(after_verb: str, own: set) -> bool:
    """Tells whether the verb's direct object is another draft or resolution than the event's."""
    m = DIRECT_OBJECT.match(after_verb)
    return bool(m) and (m.group(1) or m.group(2)) not in own


def refs_in(sent: str) -> set:
    """Returns the draft symbols and resolution numbers that a sentence names."""
    return set(re.findall(r"S/\d{4}/\d+", sent)) | set(re.findall(r"resolution (\d{4})\b", sent))


def about_event(sent: str, link: dict, own: set, other_refs: set) -> bool:
    """Tells whether a sentence is about this event.

    A sentence is skipped when it names another vote of the meeting. Inside a cluster it must also
    fit the event type: amendments for an amendment, procedure for a procedural vote, neither for
    the draft.
    """
    refs = refs_in(sent)
    if refs & other_refs and not refs & own:
        return False
    if link["cluster_size"] == 1:
        return True
    is_amendment = bool(NOT_ABOUT_DRAFT.search(sent))
    if link["event_type"] == "amendment":
        return is_amendment
    if link["event_type"] == "procedural":
        return bool(ABOUT_PROCEDURE.search(sent))
    return not is_amendment


def ambiguous(sent: str, link: dict, own: set, n_amendments: int) -> bool:
    """Tells whether a sentence is about one of several amendments, with no symbol to tell which.

    Example: 'Guyana voted in support of the third amendment presented by …' (S/PV.9866).
    """
    return (
        link["event_type"] == "amendment"
        and n_amendments > 1
        and bool(ONE_AMENDMENT.search(sent))
        and not set(re.findall(r"S/\d{4}/\d+", sent)) & own
    )


def combine(cues: list[dict]) -> str | None:
    """Returns one stated position from the cues, or "conflicting".

    Compatible cues ("abstained" and "could not support") resolve to the specific one.
    """
    positions = {c["position"] for c in cues}
    if not positions:
        return None
    if len(positions) == 1:
        return positions.pop()
    specific = positions - {"notY"}
    if len(specific) == 1 and specific <= {"N", "A"}:
        return specific.pop()
    return "conflicting"


def position_row(
    link: dict, statement: dict, other_refs: set, n_amendments: int, recorded: str | None
) -> dict:
    """Returns the statement_positions row of one link.

    Args:
        link: The statement_links row.
        statement: The statements.jsonl row of the link.
        other_refs: Draft symbols and resolution numbers of the meeting's other votes.
        n_amendments: Number of amendments voted in the cluster of the link.
        recorded: The recorded vote of the country at this event, or None.
    """
    cues = cues_in(
        statement["text"],
        link["affiliation"],
        link,
        other_refs,
        n_amendments,
        speaker=statement["speaker"],
    )
    clear = [c for c in cues if not c["ambiguous"]]
    stated = combine(clear or cues)
    # Conflict: drop cues from sentences naming another document ("we abstained during the
    # adoption of resolution 2817 (2026)", S/PV.10130), if the others agree.
    if stated == "conflicting" and (only_own := [c for c in clear if not c["foreign_ref"]]):
        clear, stated = only_own, combine(only_own)
    if stated is None:
        consistency = "no position stated"
    elif not clear:
        consistency = "ambiguous"  # only cues about "the amendment", and there are several
    elif recorded is None or stated == "conflicting":
        consistency = "not comparable"
    else:
        consistency = "consistent" if recorded in CONSISTENT[stated] else "differs"
    return {
        "link_id": link["link_id"],
        "statement_id": link["statement_id"],
        "event_id": link["event_id"],
        "meeting": link["meeting"],
        "ms_code": link["ms_code"],
        "statement_type": link["statement_type"],
        "link_scope": link["link_scope"],
        "event_type": link["event_type"],
        "stated_position": stated,
        "intended": any(c["intended"] for c in cues),
        "cue": (clear or cues)[0]["cue"] if cues else None,
        "all_cues": cues,
        "recorded_vote": recorded,
        "consistency": consistency,
    }


def main() -> None:
    """Writes statement_positions.jsonl and positions_review.md."""
    stmts = {s["statement_id"]: s for s in read_jsonl(STATEMENTS)}
    votes = {(v["event_id"], v["ms_code"]): v["ms_vote"] for v in read_jsonl(EVENT_VOTES)}
    events = read_jsonl(VOTE_EVENTS)
    n_amendments = Counter(e["cluster"] for e in events if e["event_type"] == "amendment")
    refs_of = {
        e["event_id"]: {r for r in (e["draft"], resolution_number(e["resolution"])) if r}
        for e in events
    }
    rows = []
    for ln in read_jsonl(STATEMENT_LINKS):
        if not ln["member"] or ln["collective"] or not ln["ms_code"]:
            continue  # only a member's own statement with a known country code
        others = {
            r
            for eid, rs in refs_of.items()
            if eid.split("#")[0] == ln["meeting"] and eid != ln["event_id"]
            for r in rs
        }
        recorded = votes.get((ln["event_id"], ln["ms_code"]))
        rows.append(
            position_row(
                ln, stmts[ln["statement_id"]], others, n_amendments[ln["cluster"]], recorded
            )
        )

    write_jsonl(STATEMENT_POSITIONS, rows)
    POSITIONS_REVIEW.write_text(review(rows), encoding="utf-8")
    c = Counter(r["consistency"] for r in rows)
    print(f"{len(rows)} member links: " + ", ".join(f"{n} {k}" for k, n in c.most_common()))
    print(f"-> {STATEMENT_POSITIONS}\n-> {POSITIONS_REVIEW}")


def summary(rows: list[dict]) -> str:
    """Returns one paragraph of counts for the review page."""
    c = Counter(r["consistency"] for r in rows)
    with_pos = sum(bool(r["stated_position"]) for r in rows)
    comparable = c["consistent"] + c["differs"]
    return (
        f"{len(rows)} links; {with_pos} state a position ({with_pos / max(len(rows), 1):.0%}). "
        f"Comparable with the recorded vote: {comparable}, of which consistent {c['consistent']} "
        f"({c['consistent'] / max(comparable, 1):.1%}), differs {c['differs']}. "
        f"Not comparable: {c['not comparable']} (conflicting cues or no vote). "
        f"Ambiguous: {c['ambiguous']} (a sentence about one amendment in a cluster of several)."
    )


def review(rows: list[dict]) -> str:
    """Returns the Markdown text of positions_review.md."""
    drafts = [r for r in rows if r["event_type"] == "draft"]
    out = [
        "# Stated positions: review (Execution step 5)",
        "",
        "Links of Council members' own statements. **Scope: draft votes** (what the app shows and "
        "the plan evaluates); amendment and procedural votes are scaffolding, counted separately.",
        "",
        f"**Draft votes:** {summary(drafts)}",
        "",
        f"All kinds of vote: {summary(rows)}",
        "",
        "Exit criterion (draft votes): every `differs` reviewed; ≥97 % of stated positions "
        "correct.",
        "",
        "| Kind of vote | Statement type | Links | With position | Consistent | Differs "
        "| Ambiguous |",
        "|---|---|---|---|---|---|---|",
    ]
    for kind in ("draft", "amendment", "procedural"):
        for t in ("before", "after"):
            rs = [r for r in rows if r["event_type"] == kind and r["statement_type"] == t]
            if rs:
                n = Counter(r["consistency"] for r in rs)
                out.append(
                    f"| {kind} | {t} | {len(rs)} | {sum(bool(r['stated_position']) for r in rs)} "
                    f"| {n['consistent']} | {n['differs']} | {n['ambiguous']} |"
                )
    check = [
        r
        for r in rows
        if r["consistency"] in ("differs", "not comparable", "ambiguous") and r["stated_position"]
    ]
    out += ["", f"## To review ({len(check)})", ""]
    if check:
        out += [
            "| Link | Kind of vote | Country | Recorded | Stated | Result | Cue |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in check:
            cue = " / ".join(f"[{x['position']}] {x['cue']}" for x in r["all_cues"]).replace(
                "|", "/"
            )
            out.append(
                f"| {r['link_id']} | {r['event_type']} | {r['ms_code']} | {r['recorded_vote']} | "
                f"{r['stated_position']} | {r['consistency']} | {cue[:400]} |"
            )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
