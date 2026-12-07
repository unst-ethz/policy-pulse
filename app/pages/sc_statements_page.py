"""Prototype: what Security Council members said on the record about their votes.

One fixed meeting, one card per vote event, one row per Council member. The highlighted sentences
come from the reason model (model A, `sc/reason/train.py` on the branch `simon.sc_reason`), whose
`predict` writes the scores into the statements: the sentences with a score of at least 0.5 (at
most 3), else the top sentence in grey ("Model unsure"). An expander shows the full statement with
the quoted sentences marked. The score is not calibrated yet (plan step 6), so the page shows a
three-step meter, the number on hover. A statement without scores shows "[no model output]".

A dropdown selects the meeting (`?meeting=S/PV.…`). It offers only the dev meetings (Nov-Dec 2025)
with a vote, because the model did not train on them. The test meetings (2026)
stay out until Simon has labelled them blind. Any other meeting falls back to the default,
S/PV.10046.

The page reads the MongoDB collections that the SC pipeline in notebooks/Simon/sc writes
(`meetings`, `vote_events`, `statements`; shapes in notebooks/Simon/sc/schema.py) through
app/mongo.py, not Postgres, and needs no torch. Without the data it shows a message.

The deployed app has no MongoDB. So that a visit does not block a gunicorn worker, the queries have
a short timeout, and after a failed connection the page does not try again for some minutes.
"""

import os
import re
import time
from collections.abc import Callable
from datetime import datetime
from typing import TypeVar

import pymongo
from dash import Input, Output, callback, dcc, html, register_page
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, PyMongoError

from .. import data as app_data
from ..features.resolution_list import VOTE_MAP
from ..mongo import mongo_db

register_page(
    __name__,
    path="/sc-statements",
    title="Policy Pulse: SC statements (prototype)",
)

MEETING = "S/PV.10046"
RECORD_URL = "https://docs.un.org/{symbol}"

# Reason model run whose scores the page shows (written by its `predict`).
REASON_RUN = os.environ.get("SC_REASON_RUN", "A25-e20-s3")
REASON_CUTOFF = 0.5  # not a calibrated threshold yet
REASON_MAX_SHOWN = 3

# A visit must not block a worker when MongoDB is not there (production has none).
MONGO_TIMEOUT_SECONDS = 2
MONGO_RETRY_SECONDS = 300
_mongo_down_until = 0.0  # per worker process

_VOTE_ORDER = {"Y": 0, "N": 1, "A": 2, "X": 3}
_OUTCOME_LABEL = {"adopted": "Adopted", "failed": "Not adopted", "vetoed": "Vetoed"}
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def _reason_run(statement: dict) -> dict | None:
    """Returns the reason run of a statement if it is the run the page shows, else None."""
    run = statement.get("derived", {}).get("reason_run")
    return run if run and run["run"] == REASON_RUN else None


T = TypeVar("T")


def _query(read: Callable[[Database], T]) -> T | None:
    """Runs `read` on the database with a short timeout; returns None if it fails.

    After a failed connection, it returns None at once for MONGO_RETRY_SECONDS.
    """
    global _mongo_down_until
    if time.monotonic() < _mongo_down_until:
        return None
    try:
        with pymongo.timeout(MONGO_TIMEOUT_SECONDS):
            return read(mongo_db())
    except PyMongoError as e:
        if isinstance(e, ConnectionFailure):
            _mongo_down_until = time.monotonic() + MONGO_RETRY_SECONDS
        return None


def _dev_meetings() -> list[dict]:
    """Returns the first vote event of each meeting that the selector offers, by date.

    A meeting is offered if it has a vote event in the dev period (Nov-Dec 2025). The selection is
    by date, so the list does not change with the model run that is in MongoDB. Test (2026) stays
    blind until Simon has labelled it.
    """

    def read(db: Database) -> list[dict]:
        dev = {"$gte": datetime(2025, 11, 1), "$lt": datetime(2026, 1, 1)}
        events = db.vote_events.find({"date": dev}).sort([("date", 1), ("meeting", 1), ("seq", 1)])
        out: dict[str, dict] = {}
        for e in events:
            out.setdefault(e["meeting"], e)
        return list(out.values())

    return _query(read) or []


def _event_name(event: dict) -> str:
    """Returns the symbol put to the vote, or "Procedural vote" (some have no symbol)."""
    return event["draft"] or "Procedural vote"


def _meeting_label(event: dict) -> str:
    """Returns the selector label, e.g. 'S/RES/2803 (2025) · 17 Nov 2025 · The situation …'."""
    name = event.get("resolution") or _event_name(event)
    d = event["date"]
    agenda = (event.get("agenda_title") or "").rstrip(".")
    return f"{name} · {d.day} {_MONTHS[d.month - 1]} {d.year}" + (f" · {agenda}" if agenda else "")


def _load_meeting(meeting: str) -> dict | None:
    """Returns all documents of one meeting, or None if the database does not have them."""

    def read(db: Database) -> dict | None:
        record = db.meetings.find_one({"_id": meeting})
        events = list(db.vote_events.find({"meeting": meeting}).sort("seq"))
        statements = list(db.statements.find({"meeting": meeting}).sort("seq"))
        if not events or not record:
            return None
        return {"record": record, "events": events, "statements": statements}

    return _query(read)


def _scored_sentences(statement: dict) -> list[dict] | None:
    """Returns the sentences with their reason scores (k, para, text, prob), or None."""
    if not _reason_run(statement):
        return None
    rows = [
        {"k": k, "para": x["para"], "text": x["text"], "prob": x["reason_score"]}
        for k, x in enumerate(statement["sentences"])
        if "reason_score" in x
    ]
    return rows or None


def _sentence_text(r: dict) -> str:
    """Returns the sentence with normalised spaces (a page-break join becomes one space)."""
    return re.sub(r"\s+", " ", r["text"]).strip()


def _reason_pick(sentences: list[dict]) -> tuple[set[int], float, bool]:
    """Picks the sentences to show: those at the cut-off (at most REASON_MAX_SHOWN), else the top.

    Returns:
        The positions (k) of the sentences, the top score, and whether it passes the cut-off.
    """
    top = sorted(sentences, key=lambda r: -r["prob"])
    shown = [r for r in top if r["prob"] >= REASON_CUTOFF][:REASON_MAX_SHOWN] or top[:1]
    return {r["k"] for r in shown}, top[0]["prob"], top[0]["prob"] >= REASON_CUTOFF


def _plural(n: int) -> str:
    """Returns '1 sentence' or 'n sentences'."""
    return f"{n} sentence{'' if n == 1 else 's'}"


def _omitted(n: int, where: str) -> html.Span:
    """Returns the "[…]" mark for left-out sentences; the count is in the tooltip."""
    return html.Span("[…]", className="sc-omit", title=f"{_plural(n)} {where}")


def _reason_quote(sentences: list[dict], shown: set[int]) -> list:
    """Returns the shown sentences in statement order as one block.

    Text left out before, between or after the shown sentences is marked inline with "[…]".
    """
    text: list = []
    prev = sentences[0]["k"] - 1
    for r in sentences:
        if r["k"] not in shown:
            continue
        if r["k"] > prev + 1:
            text += [_omitted(r["k"] - prev - 1, "before" if not text else "left out"), " "]
        text += [_sentence_text(r), " "]
        prev = r["k"]
    if prev < sentences[-1]["k"]:
        text.append(_omitted(sentences[-1]["k"] - prev, "after"))
    else:
        text.pop()
    return [html.Span(text, className="sc-run")]


def _full_statement(sentences: list[dict], shown: set[int], highlight: bool) -> html.Details:
    """Returns the whole statement by paragraph, with the shown sentences marked in place."""
    paras: dict[int, list] = {}
    for r in sentences:
        text = _sentence_text(r)
        part = html.Mark(text, className="sc-mark") if highlight and r["k"] in shown else text
        paras.setdefault(r["para"], []).extend([part, " "])
    return html.Details(
        [
            html.Summary(f"Full statement ({len(sentences)} sentences)"),
            html.Div([html.P(p) for _, p in sorted(paras.items())], className="sc-full"),
        ],
        className="sc-full-wrap",
    )


# Steps of the confidence meter. Words, not the score: the score is not calibrated yet.
_CONFIDENCE = [
    (0.98, 3, "Model: high"),
    (0.9, 2, "Model: medium"),
    (REASON_CUTOFF, 1, "Model: low"),
]


def _confidence(score: float) -> html.Span:
    """Returns the three-step meter for the top score, labelled with words."""
    steps, label = 0, "Model unsure"
    for cut, n, text in _CONFIDENCE:
        if score >= cut:
            steps, label = n, text
            break
    return html.Span(
        [
            html.Span(
                [html.Span(className="sc-meter-on" if i < steps else "") for i in range(3)],
                className="sc-meter",
            ),
            label,
        ],
        className="sc-confidence",
        title=f"Top sentence score {score:.2f} (model {REASON_RUN}, not calibrated)",
    )


def _country_name(iso: str) -> str:
    """Returns the app's name for a member (from member_states), else its ISO3 code."""
    return app_data.get_country_name(iso)


def _placeholder_sentence(statement: dict, vote_event_id: str) -> str:
    """Returns the sentence with the stated vote on this event, else the first sentence.

    A sentence about "the amendment" among several (`ambiguous`) is used only if no other states
    the vote.
    """
    stated = [
        (sv["ambiguous"], k)
        for k, x in enumerate(statement["sentences"])
        for sv in x.get("stated_votes", [])
        if sv["vote_event_id"] == vote_event_id
    ]
    k = min(stated)[1] if stated else 0
    return _sentence_text(statement["sentences"][k]) if statement["sentences"] else ""


def _description(event: dict) -> str:
    """Returns the title of the draft without the catalogue's "Draft resolution […]" frame."""
    text = event.get("title") or ""
    m = re.fullmatch(r"(?:Draft resolution|Amendment)?\s*\[(.*)\]", text.strip())
    return (m.group(1) if m else text).strip() or _event_name(event)


def _vote_chip(vote: str) -> html.Span:
    """Returns the coloured chip for a vote (Y, N, A or X)."""
    v = VOTE_MAP.get(vote, VOTE_MAP["X"])
    return html.Span(
        [html.Span(v["symbol"], className="sc-chip-symbol"), v["label"]],
        className="sc-chip",
        style={"color": v["color"], "borderColor": v["color"]},
    )


def _statement_line(link: dict, statement: dict, meeting: str) -> html.Div:
    """Returns one statement of a country: quote, meta line and the full statement on demand."""
    meta = ["Before the vote" if link["timing"] == "before_vote" else "After the vote"]
    speaker = statement["speaker"]
    if speaker.get("spoke_in"):
        # A note such as "English text provided by the delegation": the text is not the UN's
        # interpretation.
        note = speaker.get("spoke_in_note")
        meta.append(
            f"Spoke in {speaker['spoke_in']}; {note}"
            if note
            else f"Interpreted from {speaker['spoke_in']}"
        )
    meta.append(
        html.A(
            f"{meeting} ↗",
            href=RECORD_URL.format(symbol=meeting),
            target="_blank",
            className="sc-record-link",
        )
    )
    extra = []
    reasons = _scored_sentences(statement)
    if reasons:
        shown, score, passed = _reason_pick(reasons)
        quote = _reason_quote(reasons, shown)
        meta.append(_confidence(score))
        extra.append(_full_statement(reasons, shown, highlight=passed))
        quote_class = "sc-quote" if passed else "sc-quote sc-quote-low"
    else:
        quote = [html.Span("[no model output]", className="sc-run")]
        meta.append(html.Span("No model score", className="sc-confidence"))
        quote_class = "sc-quote sc-quote-low"
    meta_line = []
    for i, part in enumerate(meta):
        meta_line += ([html.Span("·", className="sc-dot")] if i else []) + [part]
    return html.Div(
        [
            html.Blockquote(quote, className=quote_class),
            html.Div(meta_line, className="sc-meta"),
            *extra,
        ],
        className="sc-statement",
    )


def _country_row(iso: str, vote: str, lines: list) -> html.Div:
    """Returns the row of one Council member: its vote, its name and its statements."""
    body = lines or [html.Div("No statement found", className="sc-none")]
    return html.Div(
        [
            html.Div(_vote_chip(vote), className="sc-row-vote"),
            html.Div(_country_name(iso), className="sc-row-country"),
            html.Div(body, className="sc-row-statements"),
        ],
        className="sc-row",
    )


def _card_header(event: dict, record: dict) -> html.Div:
    """Returns the header of a vote card: symbols, title, outcome, totals and meeting."""
    # Some procedural votes have no symbol; the title then says "Procedural vote".
    symbols = []
    for s in (event["draft"], event.get("resolution")):
        if s:
            symbols += ([" → "] if symbols else []) + [html.Span(s, className="sc-symbol")]
    outcome = event.get("outcome") or ""
    totals = (
        f"{event['total_yes']} yes · {event['total_no']} no · "
        f"{event['total_abstentions']} abstaining"
    )
    meeting_line = [
        event["date"].date().isoformat(),
        " · ",
        html.A(
            record["_id"],
            href=RECORD_URL.format(symbol=record["_id"]),
            target="_blank",
        ),
    ]
    if record["sources"]["ods"].get("provisional"):
        meeting_line += [" ", html.Span("Provisional record", className="sc-tag sc-tag-muted")]
    sponsors = [s["sponsor"] for s in event.get("derived", {}).get("sponsors", [])]
    header = [
        html.Div(symbols, className="sc-card-symbols"),
        html.H3(_description(event), className="sc-card-title"),
        html.Div(
            [
                html.Span(
                    _OUTCOME_LABEL.get(outcome, outcome.capitalize()),
                    className=f"sc-outcome sc-outcome-{outcome}",
                ),
                html.Span(totals, className="sc-totals"),
            ],
            className="sc-card-result",
        ),
        html.Div(meeting_line, className="sc-card-meeting"),
    ]
    if sponsors:
        summary = f"{len(sponsors)} sponsors" if len(sponsors) > 1 else "1 sponsor"
        header.append(
            html.Details(
                [html.Summary(summary), html.P(", ".join(sponsors))],
                className="sc-sponsors",
            )
        )
    return html.Div(header, className="sc-card-header")


def _vote_card(event: dict, data: dict) -> html.Div:
    """Returns the card of one vote event with one row per member."""
    record = data["record"]
    members = set(record.get("members", []))
    votes = sorted(
        event["votes"].items(),
        key=lambda iv: (_VOTE_ORDER.get(iv[1], 9), _country_name(iv[0])),
    )
    # Council members' statements on this vote (statements are in record order). Non-members are
    # not handled yet (see the follow-ups in vote_rationale_decisions.md).
    member_links = [
        (lk, st)
        for st in data["statements"]
        if st["speaker"]["affiliation"] in members
        for lk in st.get("derived", {}).get("links", [])
        if lk["vote_event_id"] == event["_id"]
    ]
    rows = []
    for iso, vote in votes:
        lines = [
            _statement_line(lk, st, record["_id"])
            for lk, st in member_links
            if st["speaker"]["affiliation"] == iso
        ]
        rows.append(_country_row(iso, vote, lines))
    return html.Div(
        [_card_header(event, record), html.Div(rows, className="sc-rows")],
        className="sc-card",
    )


_BANNER = html.Div(
    [
        html.B("Prototype. "),
        "The highlighted sentences come from an early version of the reason model. It finds a "
        "real reason in its top sentence for about 4 of 5 statements, so some highlights are "
        "wrong. The score is not calibrated yet. The prototype shows only meetings from "
        "Nov–Dec 2025 that the model did not train on. ",
        html.Br(),
        "Public statements are diplomatic acts and may not reflect all considerations behind a "
        "vote. Statements in other languages are shown in the official English interpretation, "
        "or in the English text that the delegation provided.",
    ],
    className="sc-banner",
)


def _outcome_term(outcome: str) -> html.Span:
    """Returns the coloured outcome word."""
    return html.Span(_OUTCOME_LABEL[outcome], className=f"sc-outcome sc-outcome-{outcome}")


# Charter Art. 27; the outcome itself is read from the President's announcement
# (notebooks/Simon/sc/ingest/RULES.md, sections 1 and 3.2).
_OUTCOME_BANNER = html.Div(
    [
        html.B("How a Council vote is decided. "),
        "The 15 members vote. Five are permanent: China, France, Russian Federation, "
        "United Kingdom, United States.",
        html.Ul(
            [
                html.Li(
                    [
                        _outcome_term("adopted"),
                        " at least 9 votes in favour, and no permanent member votes against.",
                    ]
                ),
                html.Li(
                    [
                        _outcome_term("vetoed"),
                        " at least 9 votes in favour, but a permanent member votes against.",
                    ]
                ),
                html.Li([_outcome_term("failed"), " fewer than 9 votes in favour."]),
            ]
        ),
        "An abstention does not stop a text. Procedural votes need 9 votes in favour and have "
        "no veto.",
    ],
    className="sc-info",
)


def _selector(meetings: list[dict], value: str) -> html.Div:
    """Returns the meeting dropdown."""
    return html.Div(
        [
            html.Label("Resolution", htmlFor="sc-meeting", className="sc-select-label"),
            dcc.Dropdown(
                id="sc-meeting",
                options=[{"label": _meeting_label(e), "value": e["meeting"]} for e in meetings],
                value=value,
                clearable=False,
                searchable=True,
                className="sc-select",
            ),
            # Writes ?meeting=… into the URL; the page router then calls layout() again.
            dcc.Location(id="sc-url", refresh="callback-nav"),
        ],
        className="sc-selector",
    )


@callback(
    Output("sc-url", "search"),
    Input("sc-meeting", "value"),
    prevent_initial_call=True,
)
def _select_meeting(meeting: str | None) -> str:
    """Puts the chosen meeting into the URL."""
    return f"?meeting={meeting}" if meeting else ""


def layout(meeting: str | None = None, **_kwargs):
    """Returns the page for `meeting` (a dev meeting; anything else gives the default)."""
    meetings = _dev_meetings()
    offered = {e["meeting"] for e in meetings}
    # Anything not offered (a train or test meeting, a typo) falls back to the default.
    if meeting not in offered:
        meeting = MEETING if MEETING in offered or not offered else meetings[-1]["meeting"]
    data = _load_meeting(meeting)
    if data is None:
        return html.Div(
            [
                html.H1("Security Council: statements on votes"),
                html.P(
                    f"Prototype data for {meeting} not found in MongoDB ({mongo_db().name}), or "
                    "MongoDB is not reachable. Run the pipeline in notebooks/Simon/sc (see its "
                    "README).",
                    className="sc-banner",
                ),
            ],
            className="sc-page",
        )
    record = data["record"]
    agenda = data["events"][0].get("agenda_title") or ""
    return html.Div(
        [
            html.H1("Security Council: statements on votes"),
            _BANNER,
            _OUTCOME_BANNER,
            _selector(meetings, meeting) if meetings else None,
            html.Div(
                [
                    html.Span(record["title"]),
                    html.Br(),
                    html.Span(agenda, className="sc-agenda"),
                ],
                className="sc-meeting",
            ),
            *[_vote_card(event, data) for event in data["events"]],
        ],
        className="sc-page",
    )
