"""Finds the position a delegation states about its vote and checks it against the record.

This is a check, not a data source. The vote of a country always comes from the roll call or the
catalogue (`vote_events.votes`). A stated vote that matches the recorded vote confirms the
statement cut, the country and the vote link; a `differs` is almost always a bug. The cue sentence
("we abstained because …") also points to the reason.

For each link of a Council member's statement (group statements included: a statement counts for
the country that gives it; no non-members), a
sentence is matched against cues whose subject is the speaker's side ("we", "my delegation", the
country's name). The cue list, its exceptions and the cases are in RULES.md (stated vote) and
PECULIARITIES.md (4.9 to 4.13).

Each cue becomes a `StatedVote` on the sentence that holds it (`sentences[k].stated_votes`). The
comparison with the recorded vote is not stored (computed on read); for the review it is
`consistent`, `differs`, `no_position_stated`, `ambiguous` or `not_comparable`. Every `differs`,
`ambiguous` and conflict goes to positions_review.md.

    uv run python -m sc.ingest.positions      # after links.py

Output: `statements` (`sentences[].stated_votes`, `derived.stated_votes_at` only),
positions_review.md.
"""

from __future__ import annotations

import re
import sys
from collections import Counter

from pymongo import UpdateOne

from sc.common import POSITIONS_REVIEW, now, resolution_number
from sc.db import MEETINGS, STATEMENTS, VOTE_EVENTS, clear, db, job_done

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
# Also "we abstained during the adoption of resolution 2817 (2026)" (S/PV.10130): the vote is on
# another text than the event's.
DIRECT_OBJECT = re.compile(
    r"^\s*(?:(?:on|during|in|at|for)\s+(?:the\s+)?(?:adoption|vote|voting)\s+(?:of|on)\s+)?"
    r"(?:of\s+)?(?:the\s+)?(?:draft\s+)?(?:resolution\s+(\d{4})|(S/\d{4}/\d+))"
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
    sentences: list[tuple[str, set]],
    affiliation: str,
    link: dict,
    other_refs: set,
    n_amendments: int = 1,
) -> list[dict]:
    """Finds the position cues in a statement for one link.

    Args:
        sentences: The sentences of the statement (page-break joins as a space), each with the
            documents it names (refs()).
        affiliation: The country of the speaker, as printed.
        link: The link, with the event's `draft`, `resolution`, `event_type`, `cluster_size`.
        other_refs: Draft symbols and resolution numbers of the meeting's other votes.
        n_amendments: Number of amendments voted in the cluster of the link.

    Returns:
        One cue per matching sentence, with its index `k`.
    """
    subject = subject_pattern(affiliation)
    own = {
        link["draft"],
        resolution_number(link["resolution"]),
    }
    possessive = rf"(?:\bour|\b(?:{own_names(affiliation)})[’']s)\s+({'|'.join(POSSESSIVE)})"
    found = []
    for k, (sent, refs) in enumerate(sentences):
        if not about_event(sent, refs, link, own, other_refs):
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
                    "k": k,
                    "position": hit[0],
                    "cue": sent.strip(),
                    "intended": bool(INTENDED.search(hit[1])),
                    "ambiguous": ambiguous(sent, refs, link, own, n_amendments),
                    "foreign_ref": bool(refs - own),
                }
            )
    return found


def other_document(after_verb: str, own: set) -> bool:
    """Tells whether the verb's direct object is another draft or resolution than the event's."""
    m = DIRECT_OBJECT.match(after_verb)
    return bool(m) and (m.group(1) or m.group(2)) not in own


def refs(mentions: list[str]) -> set:
    """Returns the draft symbols and resolution numbers in a sentence's `mentions` (links.py).

    Resolutions become their number ('S/RES/2774(2025)' gives '2774'), as a speech often omits
    the year.
    """
    return {resolution_number(m) or m for m in mentions}


def about_event(sent: str, refs: set, link: dict, own: set, other_refs: set) -> bool:
    """Tells whether a sentence is about this event.

    A sentence is skipped when it names another vote of the meeting. Inside a cluster it must also
    fit the event type: amendments for an amendment, procedure for a procedural vote, neither for
    the draft.
    """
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


def ambiguous(sent: str, refs: set, link: dict, own: set, n_amendments: int) -> bool:
    """Tells whether a sentence is about one of several amendments, with no symbol to tell which.

    Example: 'Guyana voted in support of the third amendment presented by …' (S/PV.9866).
    """
    return (
        link["event_type"] == "amendment"
        and n_amendments > 1
        and bool(ONE_AMENDMENT.search(sent))
        and not {r for r in refs if r.startswith("S/")} & own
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
    link: dict,
    sentences: list[tuple[str, set]],
    other_refs: set,
    n_amendments: int,
    recorded: str | None,
) -> dict:
    """Returns the review row of one link: the cues and their comparison with the recorded vote.

    Args:
        link: The link, with the statement and event fields that cues_in() and the review need.
        sentences: The sentences of the statement, with the documents they name.
        other_refs: Draft symbols and resolution numbers of the meeting's other votes.
        n_amendments: Number of amendments voted in the cluster of the link.
        recorded: The recorded vote of the country at this event, or None.
    """
    cues = cues_in(sentences, link["affiliation"], link, other_refs, n_amendments)
    clear = [c for c in cues if not c["ambiguous"]]
    stated = combine(clear or cues)
    # Conflict: drop cues from sentences naming another document ("we abstained during the
    # adoption of resolution 2817 (2026)", S/PV.10130), if the others agree.
    if stated == "conflicting" and (only_own := [c for c in clear if not c["foreign_ref"]]):
        clear, stated = only_own, combine(only_own)
    if stated is None:
        consistency = "no_position_stated"
    elif not clear:
        consistency = "ambiguous"  # only cues about "the amendment", and there are several
    elif recorded is None or stated == "conflicting":
        consistency = "not_comparable"
    else:
        consistency = "consistent" if recorded in CONSISTENT[stated] else "differs"
    return {
        "link_id": f"{link['vote_event_id']}~{link['statement_id'].split('#')[1]}",
        "statement_id": link["statement_id"],
        "vote_event_id": link["vote_event_id"],
        "event_type": link["event_type"],
        "timing": link["timing"],
        "iso_code": link["iso_code"],
        "stated_position": stated,
        "all_cues": cues,
        "recorded_vote": recorded,
        "consistency": consistency,
    }


def stated_vote(cue: dict, vote_event_id: str) -> dict:
    """Returns the StatedVote of one cue."""
    return {
        "vote_event_id": vote_event_id,
        "vote": "not_Y" if cue["position"] == "notY" else cue["position"],
        "intended": cue["intended"],
        "ambiguous": cue["ambiguous"],
    }


def main() -> None:
    """Writes the stated votes into the statements, and positions_review.md."""
    events = {e["_id"]: e for e in db()[VOTE_EVENTS].find()}
    members = {m["_id"]: set(m.get("members", [])) for m in db()[MEETINGS].find({}, ["members"])}
    cluster_size = Counter(e["cluster"] for e in events.values())
    n_amendments = Counter(e["cluster"] for e in events.values() if e["event_type"] == "amendment")
    refs_of = {
        eid: {r for r in (e["draft"], resolution_number(e["resolution"])) if r}
        for eid, e in events.items()
    }
    rows, ops, at = [], [], now()
    linked = {"source_dataset": "SC", "derived.links": {"$exists": True}}
    # The links name vote events by position (`#v2`). If count.py ran after links.py, `#v2` can be
    # another vote now: stop rather than compare a statement with the wrong roll call.
    stale = [
        f"{d['_id']} -> {lk['vote_event_id']}"
        for d in db()[STATEMENTS].find(linked, ["meeting", "derived.links"])
        for lk in d["derived"]["links"]
        if (ev := events.get(lk["vote_event_id"])) is None
        or (ev["draft"], ev["meeting"]) != (lk["symbol"], d["meeting"])
    ]
    if stale:
        sys.exit(f"STOP: {len(stale)} links do not match their vote event (e.g. {stale[:3]}). "
                 "Run links.py after count.py, then positions.py.")  # fmt: skip
    fields = ["meeting", "speaker", "derived.links", "sentences.text", "sentences.mentions"]
    for st in db()[STATEMENTS].find(linked, fields):
        sp = st["speaker"]
        if sp["affiliation"] not in members[st["meeting"]]:
            continue  # only a Council member's statement with a known country code
        sentences = [(re.sub(r"\s*\n\s*", " ", x["text"]), refs(x.get("mentions", [])))
                     for x in st["sentences"]]  # fmt: skip
        stated: dict[int, list[dict]] = {}
        for lk in st["derived"]["links"]:
            ev = events[lk["vote_event_id"]]
            link = {
                **lk,
                "statement_id": st["_id"],
                "event_type": ev["event_type"],
                "draft": ev["draft"],
                "cluster_size": cluster_size[ev["cluster"]],
                "affiliation": sp["affiliation_as_printed"],
                "iso_code": sp["affiliation"],
            }
            others = {
                r
                for eid, rs in refs_of.items()
                if events[eid]["meeting"] == st["meeting"] and eid != ev["_id"]
                for r in rs
            }
            row = position_row(link, sentences, others, n_amendments[ev["cluster"]],
                               ev["votes"].get(sp["affiliation"]))  # fmt: skip
            rows.append(row)
            for cue in row["all_cues"]:
                stated.setdefault(cue["k"], []).append(stated_vote(cue, ev["_id"]))
        if stated:
            update = {f"sentences.{k}.stated_votes": v for k, v in stated.items()}
            update["derived.stated_votes_at"] = at
            ops.append(UpdateOne({"_id": st["_id"]}, {"$set": update}))

    clear(["sentences.$[].stated_votes", "derived.stated_votes_at"])
    if ops:
        db()[STATEMENTS].bulk_write(ops, ordered=False)
    POSITIONS_REVIEW.write_text(review(rows), encoding="utf-8")
    c = Counter(r["consistency"] for r in rows)
    print(f"{len(rows)} member links: " + ", ".join(f"{n} {k}" for k, n in c.most_common()))
    print(f"{sum(len(r['all_cues']) for r in rows)} stated votes in "
          f"{sum(bool(r['all_cues']) for r in rows)} links, "
          f"{len({r['statement_id'] for r in rows if r['all_cues']})} statements")  # fmt: skip
    print(f"-> {POSITIONS_REVIEW}")
    job_done("positions", member_links=len(rows))


def summary(rows: list[dict]) -> str:
    """Returns one paragraph of counts for the review page."""
    c = Counter(r["consistency"] for r in rows)
    with_pos = sum(bool(r["stated_position"]) for r in rows)
    comparable = c["consistent"] + c["differs"]
    return (
        f"{len(rows)} links; {with_pos} state a position ({with_pos / max(len(rows), 1):.0%}). "
        f"Comparable with the recorded vote: {comparable}, of which consistent {c['consistent']} "
        f"({c['consistent'] / max(comparable, 1):.1%}), differs {c['differs']}. "
        f"Not comparable: {c['not_comparable']} (conflicting cues or no vote). "
        f"Ambiguous: {c['ambiguous']} (a sentence about one amendment in a cluster of several)."
    )


def review(rows: list[dict]) -> str:
    """Returns the Markdown text of positions_review.md."""
    drafts = [r for r in rows if r["event_type"] == "draft"]
    out = [
        "# Stated votes: review (Execution step 5)",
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
        "| Kind of vote | Timing | Links | With position | Consistent | Differs | Ambiguous |",
        "|---|---|---|---|---|---|---|",
    ]
    for kind in ("draft", "amendment", "procedural"):
        for t in ("before_vote", "after_vote"):
            rs = [r for r in rows if r["event_type"] == kind and r["timing"] == t]
            if rs:
                n = Counter(r["consistency"] for r in rs)
                out.append(
                    f"| {kind} | {t} | {len(rs)} | {sum(bool(r['stated_position']) for r in rs)} "
                    f"| {n['consistent']} | {n['differs']} | {n['ambiguous']} |"
                )
    check = [
        r
        for r in rows
        if r["consistency"] in ("differs", "not_comparable", "ambiguous") and r["stated_position"]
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
                f"| {r['link_id']} | {r['event_type']} | {r['iso_code']} | {r['recorded_vote']} | "
                f"{r['stated_position']} | {r['consistency']} | {cue[:400]} |"
            )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
