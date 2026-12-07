"""Reads one meeting record: the Council members, the statements and the vote events.

Works on the paragraphs from paragraphs.py. `read_record(paras, page1)` returns the composition,
the statements and the vote events with their before/after statements; `load_records()` does that
for every parsed meeting. Used by count.py, statements.py and links.py.

Reading rules (vote_rationale_decisions.md, "Linking"):
- A vote event is anchored on its roll call ("In favour:", "Against:", "Abstaining:"), which the
  record prints for every vote. The President's paragraph before it says what was put to the vote;
  the paragraph after it gives the result.
- Only the President's paragraphs open or close an event: a delegate who says "resolution 2202 was
  adopted unanimously" is just speaking.
- Votes with no Council speaker in between (amendments, then the draft) form a *cluster*.
  "Statements before the voting" attach to the cluster that follows, "statements after the
  voting" to the cluster just voted.
"""

from __future__ import annotations

import re
from collections import defaultdict
from difflib import SequenceMatcher

from sc.common import natural_key
from sc.db import MEETING_PAGES, MEETING_PARAGRAPHS, MEETINGS, db
from sc.ingest.countries import prefix_match

LABEL_VOTE = {"in favour": "Y", "against": "N", "abstaining": "A", "abstentions": "A"}
_NUMS = (
    "no one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
)
WORD_NUM = {w: i for i, w in enumerate(_NUMS.split())} | {"none": 0}
_N = r"(\d+|" + "|".join(WORD_NUM) + r")"

SYMBOL = re.compile(r"S/\d{4}/\d+(?:/Rev\.\d+)?")
VOTE_CALL = re.compile(r"to the vote|proceed to the vote|put .{0,40}to a vote|vote on", re.I)
# "received 13 votes in favour, none against and two abstentions" or "The result of the voting is
# as follows: 11 votes in favour, 2 votes against and 2 abstentions".
RESULT_COUNTS = re.compile(
    rf"\b{_N} votes? in favour(?:,? {_N} (?:votes? )?against)?(?:,? and {_N} abstentions?)?", re.I
)
ADOPTED_AS = re.compile(r"adopted(?: unanimously)?,? as resolution (\d+) \((\d{4})\)", re.I)
ADOPTED = re.compile(r"(proposal|amendment|agenda) (?:has been|is) adopted", re.I)
NOT_ADOPTED = re.compile(r"(has|have) not been adopted|was not adopted|failed to obtain", re.I)
# "negative vote of a permanent member" / "negative votes of two permanent members"
VETO = re.compile(r"negative votes? of (?:a|one|two|three|four|five|\d) permanent members?", re.I)
PROCEDURAL = re.compile(
    r"proposal|procedur|adjourn|rule 33|motion|point of order|provisional agenda", re.I
)


def _seq(text: str) -> str:
    """Returns the regex for a sequence of words in the mini-syntax of `phrase`."""
    out = ""
    for tok in re.findall(r"(?:\{[^}]*\}|\S)+", text):
        opt = re.fullmatch(r"\(([^()]+)\)", tok)
        out += rf"(?:{_seq(opt.group(1))}\s+)?" if opt else _word(tok) + r"\s+"
    return out.removesuffix(r"\s+")


def _word(tok: str) -> str:
    """Returns the regex for one word of the mini-syntax of `phrase`."""
    out = ""
    for part in re.split(r"(\{[^}]*\}|\(\w+\)|\*)", tok):
        if part == "*":
            out += r"\w*"
        elif part.startswith("{"):
            out += "(?:" + "|".join(_seq(alt) for alt in part[1:-1].split("|")) + ")"
        elif part.startswith("("):
            out += f"(?:{re.escape(part[1:-1])})?"
        else:
            out += re.escape(part)
    return out


def phrase(text: str, head: str = "", tail: str = "") -> re.Pattern:
    """Compiles a fixed wording of the record, tolerant of small variants.

    Mini-syntax: words match across any whitespace; `(the)` is an optional word; `function(s)` an
    optional ending; `vot*` any ending; `{a|b c}` alternatives (not nested). Case is ignored.
    Rules with numbers or captures in the middle stay plain regex.

    Example: "resume my function(s) as (the) President" matches "resume my functions as
    President", "resume my function as President" and "resume my functions as the President".

    Args:
        text: The wording in the mini-syntax.
        head: Raw regex placed before the wording (anchors).
        tail: Raw regex placed after the wording (captures).
    """
    if re.search(r"\{[^}]*\{", text):
        raise ValueError(f"nested braces in phrase: {text!r}")
    return re.compile(head + _seq(text) + tail, re.I)


_EOV = "{statement(s)|explanation(s) of vote|explain their vote(s)|explain its vote(s)}"
BEFORE_CALL = phrase(_EOV + " before the vot*")
AFTER_CALL = phrase(_EOV + " after the vot*")
# The President speaks for its own country: "in my capacity as the representative of X" or, at
# high-level meetings, "in my national capacity" (country from the cover page). Not "in my capacity
# as Chair of the … Committee" (a committee briefing).
NATIONAL = phrase("in my (national) capacity as (the) representative of", tail=r"\s+([^.,;]+)")
NATIONAL_OPEN = phrase(
    "statement in my (national) capacity", tail=r"(?!\s+as\s+(?:the\s+)?Chair\b)"
)
RESUME = phrase("resume my function(s) as (the) President")
FLOOR_TO_DELEGATE = phrase("give the floor to {the representative|those members|members}")
MEETING_END = phrase("{The|This} meeting {rose|was suspended}", head="^")  # "This": S/PV.10110

# Near misses: a paragraph with the loose words but not the strict rule may be a variant that the
# rule missed. count.py lists them in count_report.md. (rule, strict, loose, kind of paragraph)
NEAR_MISS = [
    (
        "national statement",
        (NATIONAL, NATIONAL_OPEN, phrase("in my capacity as (the) Chair")),
        re.compile(r"\bin\W+my\W+(?:\w+\W+)?capacity\b", re.I),
        "presiding",
    ),
    (
        "resume as President",
        RESUME,
        re.compile(r"\bresum\w*\W+(?:\w+\W+){0,4}President", re.I),
        "presiding",
    ),
    ("before the voting", BEFORE_CALL, re.compile(r"\bbefore\W+the\W+vot", re.I), "presiding"),
    ("after the voting", AFTER_CALL, re.compile(r"\bafter\W+the\W+vot", re.I), "presiding"),
    ("adopted as resolution", ADOPTED_AS, re.compile(r"\bas\W+resolution\b", re.I), "presiding"),
    ("veto", VETO, re.compile(r"\bnegative\W+votes?\b|\bveto", re.I), "presiding"),
    (
        "meeting end",
        MEETING_END,
        re.compile(r"\bmeeting\W+(?:rose|was\W+suspended|adjourn)", re.I),
        "narration",
    ),
]
AFFILIATION = re.compile(r"^\s*\(([^)]+)\)")
# Roll-call labels, also when the PDF glues them to the end of a list ("…of America Against:").
ROLL_LABEL = re.compile(
    r"\b(In favour|Against|Abstaining|Abstentions|Did not participate(?: in the voting)?"
    r"|Not participating"
    r"|Absent)\s*:",
    re.I,
)
SPOKE_IN = re.compile(r"\(spoke in ([^)]+)\)", re.I)


def num(s: str | None) -> int:
    """Returns the integer of a digit string or a number word ('two'); 0 for None."""
    return 0 if s is None else int(s) if s.isdigit() else WORD_NUM[s.lower()]


# A person on the cover page: "Mr. Bonnafont", "Mrs. Blokar Drobič", "H.E. Ms. …".
TITLE = re.compile(
    r"^(?:Mr|Ms|Mrs|Miss|Dr|Sir|Dame|Lord|Lady|Baroness|Baron|H\.\s?E|His|Her|Prince|Princess|"
    r"Sheikh|Sheikha|Ambassador)\b"
)
# A name with dot leaders: "France . . . . .", "United Kingdom … Northern Ireland  . ." (two dots,
# S/PV.10052).
LEADERS = re.compile(r"^(.+?)\s*(?:\.\s*){2,}$")


def composition(page1: str) -> tuple[list[str], str | None, dict[str, str]]:
    """Reads the cover page.

    Layouts seen in years 80–81: a country with dot leaders, then its representative; a country
    without dot leaders (S/PV.10068); a country name over two lines; the President's country in
    brackets, over two lines (S/PV.10101), or without brackets (S/PV.10066).

    Returns:
        The Council members as printed, the President's country, and a map from each member to
        its representative at this meeting ("France ……… Mr. Bonnafont").
    """
    members, president, reps, mode, last, pres_name = [], None, {}, None, None, None
    bracket = None  # the President's country, while it runs over several lines
    pending = None  # a member name without dot leaders, or the first line of a long name

    def add_member(name: str) -> None:
        nonlocal last
        last = name.strip()
        members.append(last)

    for ln in (x.strip() for x in page1.splitlines()):
        dotted = LEADERS.match(ln)
        if ln.startswith(("President:", "Members:")):
            mode = ln.split(":")[0].lower()
        elif ln.startswith("Agenda"):
            break
        elif not ln or mode is None:
            continue
        elif mode == "president" and (ln.startswith("(") or bracket is not None):
            # "(United Kingdom of Great Britain" + "and Northern Ireland)" (S/PV.10101)
            bracket = f"{bracket} {ln}" if bracket is not None else ln
            if bracket.endswith(")"):
                president, bracket = bracket[1:-1].strip(), None
        elif mode == "president" and (dotted or TITLE.match(ln)) and pres_name is None:
            pres_name = (dotted.group(1) if dotted else ln).strip()
        elif mode == "president" and pres_name and president is None:
            president = ln  # "Slovenia" without brackets (S/PV.10066)
        elif mode == "members" and dotted:
            add_member(f"{pending} {dotted.group(1)}" if pending else dotted.group(1))
            pending = None
        elif mode == "members" and TITLE.match(ln):
            if pending:  # "Algeria" + "Ms. Bendjama" (S/PV.10068)
                add_member(pending)
                pending = None
            if last and last not in reps:
                reps[last] = ln
        elif mode == "members" and last and last not in reps and not pending:
            reps[last] = ln  # a representative printed without a title
        elif mode == "members":
            pending = f"{pending} {ln}" if pending else ln
    if pending and mode == "members":
        add_member(pending)
    if president and president not in members:
        members.append(president)
    if president and pres_name:
        reps[president] = pres_name
    return sorted(members), president, reps


def surname(name: str) -> str:
    """Returns the lower-case last word of a name: 'Ms. Nancy Abdulla' gives 'abdulla'."""
    return name.split()[-1].lower().strip(".,") if name.split() else ""


def country_from_cover(speaker: str, reps: dict[str, str]) -> str | None:
    """Returns the member whose cover representative has the speaker's surname, if only one has.

    Used for headings without a country ("President Musar:", "Mr. Bonnafont (spoke in French):").
    """
    words = {w.lower().strip(".,") for w in speaker.split()}
    hits = [c for c, rep in reps.items() if surname(rep) in words]
    return hits[0] if len(hits) == 1 else None


# The President's last words before a speaker whose heading has no country: "I now give the floor
# to the representative of Egypt." (S/PV.10011), "… to His Excellency Mr. Petr Pavel, President of
# the Czech Republic." (S/PV.10004).
FLOOR = re.compile(r"give the floor to (.+?)\.?\s*$", re.S)
FLOOR_REP = re.compile(
    r"^(?:the )?(?:representative|(?:Permanent )?[Oo]bserver) of (?:the )?(.+?)"
    r"(?: to the United Nations)?$"
)
FLOOR_TITLE = re.compile(
    r"^(?:(?:Transitional|Acting|Interim) )?(?:President|Vice-President|Prime Minister|"
    r"Deputy Prime Minister|Chancellor|King|Emir) of (?:the )?(.+)$"
)
# "President of the European Council", "… of the International Committee of the Red Cross".
NOT_A_STATE = re.compile(
    r"\b(?:Council|Committee|Commission|Union|Organi[sz]ation|Red Cross|Bank|Fund|Court|"
    r"Assembly|Agency|Authority|Federation of)\b"
)


def country_from_floor(previous: dict | None, speaker: str) -> str | None:
    """Returns the country (or observer) that the President names when giving the floor, or None.

    Args:
        previous: The statement just before the speaker's statement.
        speaker: The speaker as printed ("President Pavel", "Mr. Mahmoud").

    The 'representative/observer of X' form is the Council's fixed wording. The title form
    ('Mr. Petr Pavel, President of the Czech Republic') counts only if it names the speaker's
    surname and X is not an organisation.
    """
    if not previous or previous["role"] != "presiding":
        return None
    m = FLOOR.search(previous["text"][-400:])
    if not m:
        return None
    called = " ".join(m.group(1).split())
    if r := FLOOR_REP.match(called):
        return r.group(1)
    name, _, title = called.partition(", ")
    t = FLOOR_TITLE.match(title)
    if t and speaker.split()[-1] in name.split() and not NOT_A_STATE.search(t.group(1)):
        return t.group(1)
    return None


def turns(paras: list[dict]) -> list[dict]:
    """Tags the body paragraphs with their speaker turn.

    Adds `turn`, `role` (presiding or speaker), `speaker`, `affiliation` and `spoke_in` (the
    language of the original, from the speaker heading) to each paragraph.
    """
    items, turn, role, speaker, affiliation, spoke_in = [], 0, None, None, None, None
    for p in paras:
        if p["kind"] == "front matter" or p["is_footnote"]:
            continue
        kind = p["kind"]
        if p["style"] == "bold" and not p["lead_bold"]:
            kind, role, speaker, affiliation = "heading", None, None, None
        elif p["lead_bold"]:
            turn += 1
            speaker = p["lead_bold"]
            role = "presiding" if re.match(r"The (Acting )?President", speaker) else "speaker"
            head = p["text"][len(speaker) :].lstrip(" :")  # "(France) (spoke in French): …"
            head = head[: head.find(":")] if ":" in head[:150] else head[:150]
            affiliation = _affiliation(head) if role == "speaker" else None
            spoke_in = m.group(1).strip() if (m := SPOKE_IN.search(head)) else None
        elif p["style"] == "italic" and kind == "text":
            kind = "narration"
        items.append(
            {
                **p,
                "kind": kind,
                "turn": turn,
                "role": role,
                "speaker": speaker,
                "affiliation": affiliation,
                "spoke_in": spoke_in,
            }
        )
    return items


def _affiliation(rest: str) -> str | None:
    """Returns 'France' for '(France) (spoke in French): …' and None for '(spoke in Chinese): …'.

    A stray colon before the bracket is tolerated ('Mr. Bonnafont: (France)', S/PV.10098).
    """
    rest = rest.lstrip(" :")
    while m := AFFILIATION.match(rest):
        if not m.group(1).lower().startswith("spoke in"):
            return m.group(1).strip()
        rest = rest[m.end() :]
    return None


def vote_events(items: list[dict]) -> list[dict]:
    """Returns one event per roll call, with what was voted on and the announced result."""
    events, i = [], 0
    while i < len(items):
        if items[i]["kind"] != "vote label":
            i += 1
            continue
        start, texts = i, []
        # The roll call spans the label and list paragraphs. It also includes (PECULIARITIES.md)
        # a label that paragraphs.py missed, a list after a label glued to the previous paragraph,
        # and a list that runs on over a page break (ends in ",").
        while i < len(items) and (
            items[i]["kind"] in ("vote label", "vote list")
            or (
                texts
                and not items[i]["lead_bold"]
                and (
                    ROLL_LABEL.fullmatch(items[i]["text"].strip())
                    or ROLL_LABEL.search(texts[-1][-30:])
                    or texts[-1].rstrip().endswith(",")
                )
            )
        ):
            texts.append(items[i]["text"])
            i += 1
        parts = ROLL_LABEL.split(" ".join(texts))  # ["", "In favour", "Algeria, …", "Against", …]
        lists = {
            label.lower(): [
                n.strip() for n in names.split(",") if n.strip().lower() not in ("", "none")
            ]
            for label, names in zip(parts[1::2], parts[2::2], strict=True)
        }
        call = _find(
            items, range(start - 1, max(-1, start - 12), -1), VOTE_CALL, stop_at_speaker=True
        )
        result = _find(
            items, range(i, min(len(items), i + 3)), RESULT_COUNTS, ADOPTED_AS, NOT_ADOPTED
        )
        events.append(
            {
                "roll_start": start,
                "roll_end": i - 1,
                "call": call,
                "result": result,
                "lists": lists,
                **_describe(items, start, call, result),
            }
        )
    return events


def _find(items, positions, *patterns, stop_at_speaker=False) -> int | None:
    """Returns the index of the first President's paragraph in `positions` matching a pattern."""
    for j in positions:
        it = items[j]
        if it["role"] == "presiding" and any(p.search(it["text"]) for p in patterns):
            return j
        if stop_at_speaker and (it["role"] == "speaker" or it["kind"] == "heading"):
            return None
    return None


def _describe(items, roll_start, call_idx, result_idx) -> dict:
    """Returns type, draft, resolution, outcome, announced counts and flags of one vote event."""
    call = items[call_idx]["text"] if call_idx is not None else ""
    result = items[result_idx]["text"] if result_idx is not None else ""
    flags = [f for f, ok in (("no_vote_call", call), ("no_result", result)) if not ok]

    if "amendment" in call.lower():
        event_type = "amendment"
    elif PROCEDURAL.search(call):
        event_type = "procedural"
    elif "draft resolution" in call.lower() or "resolution" in result.lower():
        event_type = "draft"
    else:
        event_type = "other"

    symbols = SYMBOL.findall(call)
    if not symbols and event_type == "draft":
        # "…the vote on the draft resolution before it": the symbol is in the President's earlier
        # "Members of the Council have before them document S/2026/23" paragraph.
        for it in reversed(items[:roll_start]):
            if it["kind"] == "heading":
                break
            if (
                it["role"] == "presiding"
                and "draft resolution" in it["text"]
                and SYMBOL.search(it["text"])
            ):
                symbols = SYMBOL.findall(it["text"])
                break
    if len(set(symbols)) > 1:
        flags.append("several_symbols_in_call")

    m_res = ADOPTED_AS.search(result)
    outcome = (
        "adopted"
        if m_res or ADOPTED.search(result)
        else "vetoed"
        if VETO.search(result)
        else "failed"
        if NOT_ADOPTED.search(result)
        else None
    )
    m_cnt = RESULT_COUNTS.search(result)
    return {
        "event_type": event_type,
        "draft": symbols[-1] if symbols else None,
        "resolution": f"S/RES/{m_res.group(1)}({m_res.group(2)})" if m_res else None,
        "outcome": outcome,
        "announced": tuple(num(g) for g in m_cnt.groups()) if m_cnt else None,
        "flags": flags + ([] if outcome else ["no_outcome"]),
    }


def statements(
    items: list[dict], president: str | None = None
) -> tuple[list[dict], dict[int, dict]]:
    """Cuts the body into statements.

    One statement per speaker turn. The President's turns give `presiding` statements, except the
    part between "in my capacity as the representative of X" and "I now resume my functions":
    that part is a `national` statement of X (the `president` country when the wording names none).
    Headings, narration and roll calls belong to no statement.

    Returns:
        The statements and a map from item index to statement.
    """
    out, of_item, cur, agenda = [], {}, None, None
    for j, it in enumerate(items):
        if it["kind"] == "heading":
            agenda, cur = it["text"], None
            continue
        if it["kind"] != "text" or it["role"] is None:
            continue
        text = it["text"]
        if (
            it["role"] == "presiding"
            and cur
            and cur["role"] == "national"
            and cur["turn"] == it["turn"]
        ):
            if RESUME.search(text):  # back to presiding; the resume line is a presiding remark
                cur = None
            else:
                _extend(cur, j, it, of_item)
                continue
        nat = it["role"] == "presiding" and (NATIONAL.search(text) or NATIONAL_OPEN.search(text))
        role = it["role"]
        if cur is None or cur["turn"] != it["turn"] or cur["role"] != role:
            cur = _new(out, it, role, agenda)
        _extend(cur, j, it, of_item)
        if nat:  # the national statement starts with the next paragraph
            # "of the Russian Federation"; else ("as Minister for Foreign Affairs") the President's
            country = re.sub(r"^the\s+", "", nat.group(1).strip()) if nat.groups() else president
            cur = _new(out, it, "national", agenda, affiliation=country)
    for s in out:
        s["text"] = "\n\n".join(s.pop("paras_text"))
        s["national"] = s["role"] == "national"
    out = [s for s in out if s["text"]]  # e.g. a national statement announced but never made
    for seq, s in enumerate(out, 1):
        s["seq"] = seq
    return out, of_item


def _new(
    out: list, it: dict, role: str, agenda: str | None, affiliation: str | None = None
) -> dict:
    """Appends an empty statement to `out` and returns it."""
    s = {
        "seq": None,
        "turn": it["turn"],
        "role": role,
        "speaker": it["speaker"],
        "affiliation": affiliation or it["affiliation"],
        "spoke_in": it["spoke_in"],
        "agenda": agenda,
        "first_para": None,
        "first_page": None,
        "last_para": None,
        "n_paragraphs": 0,
        "paras_text": [],
    }
    out.append(s)
    return s


def _extend(s: dict, j: int, it: dict, of_item: dict) -> None:
    """Adds paragraph `it` (item index `j`) to statement `s`."""
    s["first_para"] = s["first_para"] or it["para"]
    s["first_page"] = s["first_page"] or it["page"]
    s["last_para"] = it["para"]
    s["n_paragraphs"] += 1
    s["paras_text"].append(it["text"])
    of_item[j] = s


def attach_statements(items: list[dict], events: list[dict], of_item: dict) -> list[dict]:
    """Sets `cluster`, `before` and `after` (statement lists) on the events.

    Only `speaker` and `national` statements are attached. A state machine runs over the
    paragraphs: "voting" inside a cluster, "after" once its last result is announced, "before"
    after the President's "statements before the voting", "none" otherwise.

    Returns:
        The statements that belong to no vote.
    """
    clusters: list[list[dict]] = []
    for ev in events:
        prev = clusters[-1][-1] if clusters else None
        between = items[_end(prev) + 1 : ev["roll_start"]] if prev else [None]
        if prev and not any(it["role"] == "speaker" or it["kind"] == "heading" for it in between):
            clusters[-1].append(ev)
        else:
            clusters.append([ev])
    for c, evs in enumerate(clusters):
        for ev in evs:
            ev.update(cluster=c, cluster_size=len(evs), before=[], after=[], before_announced=False)
    starts = {evs[0]["roll_start"]: evs[0] for evs in clusters}  # "before" goes on the first event
    ends = {_end(evs[-1]): evs[-1] for evs in clusters}  # "after" goes on the last event

    state, target, pending, announced, unattached, seen = "none", None, [], False, [], set()
    for j, it in enumerate(items):
        stmt = of_item.get(j)
        if j in starts:  # first roll call of a cluster: pending statements were its "before" block
            target = starts[j]
            target["before"], target["before_announced"] = pending, announced
            state, pending, announced = "voting", [], False
        elif j in ends:
            state, target = "after", ends[j]
        elif it["kind"] == "heading" or (
            it["kind"] == "narration" and MEETING_END.match(it["text"])
        ):
            unattached += pending
            state, target, pending, announced = "none", None, [], False
        elif stmt and stmt["role"] in ("speaker", "national"):
            if stmt["seq"] not in seen:
                seen.add(stmt["seq"])
                if state == "after":
                    target["after"].append(stmt)
                elif state in ("before", "none"):
                    pending.append(stmt)
                else:  # "voting": no block can hold it; keep it visible as unattached
                    unattached.append(stmt)
        elif it["role"] == "presiding" and it["kind"] == "text":
            text = it["text"]
            if BEFORE_CALL.search(text):
                unattached += pending  # statements before the announcement are not part of it
                state, pending, announced = "before", [], True
            elif state == "after" and not (
                AFTER_CALL.search(text)
                or RESUME.search(text)
                or NATIONAL.search(text)
                or NATIONAL_OPEN.search(text)
                or FLOOR_TO_DELEGATE.search(text)
            ):
                state, target = "none", None  # any other intervention closes the explanations
    return unattached + pending


def _end(ev: dict) -> int:
    """Returns the item index where an event ends (its result, else its last roll-call line)."""
    return ev["result"] if ev["result"] is not None else ev["roll_end"]


def near_misses(items: list[dict], of_item: dict) -> list[dict]:
    """Returns the paragraphs that have the loose words of a NEAR_MISS rule but not its strict form.

    "presiding" means the President's own remarks, not its national statements.
    """
    out = []
    for j, it in enumerate(items):
        presiding = it["role"] == "presiding" and it["kind"] == "text"
        if presiding and of_item.get(j, {}).get("role") == "national":
            continue
        kind = "presiding" if presiding else it["kind"]
        for rule, strict, loose, where in NEAR_MISS:
            hit = loose.search(it["text"]) if kind == where else None
            pats = strict if isinstance(strict, tuple) else (strict,)
            if hit and not any(p.search(it["text"]) for p in pats):
                a, b = max(0, hit.start() - 70), hit.end() + 50
                out.append({"rule": rule, "para": it["para"], "text": it["text"][a:b]})
    return out


def _set_affiliations(stmts: list[dict], members: list[str], reps: dict[str, str]) -> None:
    """Sets `affiliation_source` on each statement, and the country from the cover page if needed.

    Whether a speaker is a Council member is decided later, by ISO3 (`meetings.members`).
    """
    for i, s in enumerate(stmts):
        s["affiliation_source"] = "national statement" if s["national"] else "heading"
        if s["role"] == "speaker" and not s["affiliation"]:
            s["affiliation"] = country_from_cover(s["speaker"], reps)
            s["affiliation_source"] = "cover" if s["affiliation"] else None
            if not s["affiliation"]:
                s["affiliation"] = country_from_floor(stmts[i - 1] if i else None, s["speaker"])
                s["affiliation_source"] = "floor" if s["affiliation"] else None
        elif not s["affiliation"]:
            s["affiliation_source"] = None
        elif s["role"] == "speaker" and not any(prefix_match(s["affiliation"], m) for m in members):
            # A misspelt member ("Mr. Dharmadhikari (Franch)", S/PV.10137) is corrected only when
            # the cover names this speaker for that member and the spelling is close.
            c = country_from_cover(s["speaker"], reps)
            if c and SequenceMatcher(None, s["affiliation"].lower(), c.lower()).ratio() >= 0.75:
                s["affiliation_source"] = f"cover (heading misspelt: {s['affiliation']})"
                s["affiliation"] = c


def read_record(paras: list[dict], page1: str) -> dict:
    """Reads one meeting record.

    Args:
        paras: The paragraphs of the meeting (paragraphs.py output).
        page1: The raw text of the cover page.

    Returns:
        A dict with `members`, `president`, `statements`, `events` (with before/after blocks),
        `unattached` (statements of a country that belong to no vote), `speakers`, `headings`
        (the agenda items, in order) and `near_misses`.
    """
    members, president, reps = composition(page1)
    items = turns(paras)
    stmts, of_item = statements(items, president)
    _set_affiliations(stmts, members, reps)
    events = vote_events(items)
    unattached = attach_statements(items, events, of_item)
    for ev in events:
        first = items[ev["call"] if ev["call"] is not None else ev["roll_start"]]
        ev["first_para"], ev["first_page"] = first["para"], first["page"]
        ev["last_para"] = items[_end(ev)]["para"]
    speakers = {s["affiliation"] for s in stmts if s["role"] == "speaker" and s["affiliation"]}
    return {
        "members": members,
        "president": president,
        "statements": stmts,
        "events": events,
        "unattached": [s for s in unattached if s["affiliation"]],
        "speakers": speakers,
        "headings": list(dict.fromkeys(it["text"] for it in items if it["kind"] == "heading")),
        "near_misses": near_misses(items, of_item),
    }


def load_records() -> list[tuple[dict, dict]]:
    """Returns (meeting document, `read_record` result) for every meeting with paragraphs."""
    meetings = {m["_id"]: m for m in db()[MEETINGS].find()}
    paras = defaultdict(list)
    for p in db()[MEETING_PARAGRAPHS].find({}, {"_id": 0}).sort([("symbol", 1), ("para", 1)]):
        paras[p["symbol"]].append(p)
    page1 = {r["_id"]: (r["pages"] or [""])[0]
             for r in db()[MEETING_PAGES].find({}, {"pages": {"$slice": 1}})}  # fmt: skip
    return [
        (meetings[s], read_record(paras[s], page1.get(s, "")))
        for s in sorted(paras, key=natural_key)
    ]
