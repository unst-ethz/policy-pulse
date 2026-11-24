"""Prototype: what Security Council members said on the record about their votes.

One fixed meeting, one card per vote event, one row per Council member. The highlighted sentences
come from the reason model (model A, notebooks/Simon/sc/reason/train.py), run offline with
`predict`: the sentences with a score of at least 0.5 (at most 3), else the top sentence in grey
("Model unsure"). An expander shows the full statement with the quoted sentences marked. The score
is not calibrated yet (plan step 6), so the page shows a three-step meter, the number on hover.
A statement without scores falls back to a placeholder: the sentence that states the vote, else
the first sentence.

A dropdown selects the meeting (`?meeting=S/PV.…`). It offers only the dev meetings (Nov-Dec 2025)
with a vote and predictions, because the model did not train on them. The test meetings (2026)
stay out until Simon has labelled them blind. Any other meeting falls back to the default,
S/PV.10046.

The page reads the JSON Lines files of the offline pipeline in notebooks/Simon/sc, not Postgres,
and needs no torch. The files are gitignored; without them the page shows a message.
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from dash import Input, Output, callback, dcc, html, register_page

from .. import data as app_data
from ..features.resolution_list import VOTE_MAP

register_page(
    __name__,
    path="/sc-statements",
    title="Policy Pulse: SC statements (prototype)",
)

MEETING = "S/PV.10046"
RECORD_URL = "https://docs.un.org/{symbol}"

# Same rule as notebooks/Simon/sc/common.py (the app must not import from notebooks/).
_REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SC_DATA_DIR", _REPO_ROOT / "data" / "sc_meeting_records"))
# Reason model run whose `predict` output the page shows:
# reason/runs/<run>/predictions_<split>.jsonl.
REASON_RUN = os.environ.get("SC_REASON_RUN", "A25-e20-s3")
REASON_SENTENCES = Path("reason") / "sentences_v1.jsonl"
REASON_CUTOFF = 0.5  # not a calibrated threshold yet
REASON_MAX_SHOWN = 3

_VOTE_ORDER = {"Y": 0, "N": 1, "A": 2, "X": 3}
_OUTCOME_LABEL = {"adopted": "Adopted", "failed": "Not adopted", "vetoed": "Vetoed"}

# "Mr. Fu Cong (China) (spoke in Chinese): " / "Nebenzia (Russian Federation): " at the start of a
# statement or of a cue sentence. National statements by the President have no such prefix.
_SPEAKER_PREFIX = re.compile(r"^[^():\n]{1,80}\([^()]+\)(?:\s*\(spoke in [^()]+\))?\s*:\s*")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"])")
_TITLE_ABBREV = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|No|St)\.$")


def _read_jsonl(name: str, keep) -> list[dict]:
    """Returns the rows of a pipeline file for which `keep(row)` is true."""
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return [row for row in map(json.loads, f) if keep(row)]


_INPUTS = (
    "vote_events.jsonl",
    "event_votes.jsonl",
    "statement_links.jsonl",
    "statement_positions.jsonl",
    "meetings.jsonl",
    "statements.jsonl",
    str(REASON_SENTENCES),
)


def _prediction_files() -> list[Path]:
    """Returns the prediction files of the shown reason-model run."""
    return sorted((DATA_DIR / "reason" / "runs" / REASON_RUN).glob("predictions_*.jsonl"))


def _inputs_stamp() -> tuple:
    """Returns the modification times of the pipeline outputs.

    A pipeline re-run changes the stamp, so the cached meeting is read again without a restart.
    """
    paths = [DATA_DIR / name for name in _INPUTS] + _prediction_files()
    return tuple((p, p.stat().st_mtime_ns if p.exists() else None) for p in paths)


@lru_cache(maxsize=2)
def _dev_meetings(_stamp: tuple) -> list[dict]:
    """Returns the first vote event of each meeting that the selector offers, by date.

    A meeting is offered if it has a vote event and dev predictions. Only dev: the model trained
    on the train meetings, and test (2026) stays blind until Simon has labelled it.
    """
    path = DATA_DIR / "reason" / "runs" / REASON_RUN / "predictions_dev.jsonl"
    try:
        with open(path, encoding="utf-8") as f:
            scored = {json.loads(line)["statement_id"].split("#")[0] for line in f}
        events = _read_jsonl("vote_events.jsonl", lambda r: r["meeting"] in scored)
    except FileNotFoundError:
        return []
    out: dict[str, dict] = {}
    for e in sorted(events, key=lambda e: (e["date"], e["meeting"], e["event_seq"])):
        out.setdefault(e["meeting"], e)
    return list(out.values())


def _meeting_label(event: dict) -> str:
    """Returns the selector label, e.g. 'S/RES/2803 (2025) · 17 Nov 2025 · The situation …'."""
    name = event.get("resolution") or event["draft"]
    y, mo, d = event["date"].split("-")
    month = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[int(mo) - 1]
    agenda = (event.get("agenda") or "").rstrip(".")
    return f"{name} · {int(d)} {month} {y}" + (f" · {agenda}" if agenda else "")


@lru_cache(maxsize=12)
def _load_meeting(meeting: str, _stamp: tuple) -> dict | None:
    """Returns all rows of one meeting, or None if the pipeline output is not on this machine."""
    try:
        events = _read_jsonl("vote_events.jsonl", lambda r: r["meeting"] == meeting)
        event_ids = {e["event_id"] for e in events}
        votes = _read_jsonl("event_votes.jsonl", lambda r: r["event_id"] in event_ids)
        links = _read_jsonl("statement_links.jsonl", lambda r: r["meeting"] == meeting)
        positions = _read_jsonl("statement_positions.jsonl", lambda r: r["meeting"] == meeting)
        records = _read_jsonl("meetings.jsonl", lambda r: r["symbol"] == meeting)
        # statements.jsonl is ~50 MB: parse only the lines that can belong to this meeting.
        needle = f'"{meeting}'
        statements = {}
        with open(DATA_DIR / "statements.jsonl", encoding="utf-8") as f:
            for line in f:
                if needle in line:
                    s = json.loads(line)
                    if s["symbol"] == meeting:
                        statements[s["statement_id"]] = s
    except FileNotFoundError:
        return None
    if not events or not records:
        return None
    return {
        "reasons": _load_reasons(meeting),
        "record": records[0],
        "events": sorted(events, key=lambda e: e["event_seq"]),
        "votes": votes,
        "links": links,
        "cues": {p["link_id"]: p.get("cue") for p in positions},
        "statements": statements,
    }


def _load_reasons(meeting: str) -> dict[str, list[dict]]:
    """Returns the scored sentences of the meeting by statement, or {} without predictions."""
    prefix = f"{meeting}#"
    scores = {}
    for path in _prediction_files():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if prefix in line:
                    r = json.loads(line)
                    if r["statement_id"].startswith(prefix):
                        scores[r["sentence_id"]] = r["prob"]
    if not scores:
        return {}
    out: dict[str, list[dict]] = {}
    try:
        with open(DATA_DIR / REASON_SENTENCES, encoding="utf-8") as f:
            for line in f:
                if prefix in line:
                    r = json.loads(line)
                    if r["meeting"] == meeting and r["sentence_id"] in scores:
                        r["prob"] = scores[r["sentence_id"]]
                        out.setdefault(r["statement_id"], []).append(r)
    except FileNotFoundError:
        return {}
    for rows in out.values():
        rows.sort(key=lambda r: r["k"])
    return out


def _sentence_text(r: dict) -> str:
    """Returns the sentence with normalised spaces and, for the first one, no speaker prefix."""
    text = re.sub(r"\s+", " ", r["text"]).strip()
    return _strip_speaker(text) if r["k"] == 0 else text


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


def _country_name(vote: dict) -> str:
    """Returns the app's name for a member; the catalogue and the record spell names differently."""
    name = app_data.get_country_name(vote["ms_code"])
    return name if name != vote["ms_code"] else vote["ms_name"].title()


def _strip_speaker(text: str) -> str:
    """Removes a leading "Mr. Fu Cong (China) (spoke in Chinese):" from a text."""
    return _SPEAKER_PREFIX.sub("", text.strip(), count=1)


def _first_sentence(text: str) -> str:
    """Returns the first sentence of a text; "Mr." and similar do not end it."""
    for m in _SENTENCE_END.finditer(text):
        if not _TITLE_ABBREV.search(text[: m.start()]):
            return text[: m.start()].strip()
    return text.split("\n\n")[0].strip()


def _placeholder_sentence(statement_text: str, cue: str | None) -> str:
    """Returns the stated-position sentence, else the first sentence (no model score)."""
    if cue:
        return _strip_speaker(cue)
    return _first_sentence(_strip_speaker(statement_text))


def _description(event: dict) -> str:
    """Returns the title of the draft without the catalogue's "Draft resolution […]" frame."""
    text = event.get("description") or ""
    m = re.fullmatch(r"(?:Draft resolution|Amendment)?\s*\[(.*)\]", text.strip())
    return (m.group(1) if m else text).strip() or event["draft"]


def _vote_chip(vote: str) -> html.Span:
    """Returns the coloured chip for a vote (Y, N, A or X)."""
    v = VOTE_MAP.get(vote, VOTE_MAP["X"])
    return html.Span(
        [html.Span(v["symbol"], className="sc-chip-symbol"), v["label"]],
        className="sc-chip",
        style={"color": v["color"], "borderColor": v["color"]},
    )


def _statement_line(
    link: dict, statement: dict, cue: str | None, meeting: str, reasons: list[dict] | None
) -> html.Div:
    """Returns one statement of a country: quote, meta line and the full statement on demand."""
    meta = ["Before the vote" if link["statement_type"] == "before" else "After the vote"]
    if statement.get("spoke_in"):
        meta.append(f"Interpreted from {statement['spoke_in']}")
    meta.append(
        html.A(
            f"{meeting} ↗",
            href=RECORD_URL.format(symbol=meeting),
            target="_blank",
            className="sc-record-link",
        )
    )
    extra = []
    if reasons:
        shown, score, passed = _reason_pick(reasons)
        quote = _reason_quote(reasons, shown)
        meta.append(_confidence(score))
        extra.append(_full_statement(reasons, shown, highlight=passed))
        quote_class = "sc-quote" if passed else "sc-quote sc-quote-low"
    else:
        quote = [html.Span(_placeholder_sentence(statement["text"], cue), className="sc-run")]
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


def _country_row(vote: dict, lines: list) -> html.Div:
    """Returns the row of one Council member: its vote, its name and its statements."""
    body = lines or [html.Div("No statement found", className="sc-none")]
    return html.Div(
        [
            html.Div(_vote_chip(vote["ms_vote"]), className="sc-row-vote"),
            html.Div(_country_name(vote), className="sc-row-country"),
            html.Div(body, className="sc-row-statements"),
        ],
        className="sc-row",
    )


def _card_header(event: dict, record: dict) -> html.Div:
    """Returns the header of a vote card: symbols, title, outcome, totals and meeting."""
    symbols = [html.Span(event["draft"], className="sc-symbol")]
    if event.get("resolution"):
        symbols += [" → ", html.Span(event["resolution"], className="sc-symbol")]
    outcome = event.get("outcome") or ""
    totals = (
        f"{event['total_yes']} yes · {event['total_no']} no · "
        f"{event['total_abstentions']} abstaining"
    )
    meeting_line = [
        event["date"],
        " · ",
        html.A(
            record["symbol"],
            href=RECORD_URL.format(symbol=record["symbol"]),
            target="_blank",
        ),
    ]
    if record.get("provisional"):
        meeting_line += [" ", html.Span("Provisional record", className="sc-tag sc-tag-muted")]
    sponsors = event.get("sponsors") or []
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
    meeting = data["record"]["symbol"]
    votes = sorted(
        (v for v in data["votes"] if v["event_id"] == event["event_id"]),
        key=lambda v: (_VOTE_ORDER.get(v["ms_vote"], 9), _country_name(v)),
    )
    # Council members' own statements on this vote. Group statements and non-members are not
    # handled yet (see the follow-ups in vote_rationale_decisions.md).
    member_links = sorted(
        (
            lk
            for lk in data["links"]
            if lk["event_id"] == event["event_id"] and lk["member"] and lk["ms_code"]
        ),
        key=lambda lk: data["statements"].get(lk["statement_id"], {}).get("seq", 0),
    )
    rows = []
    for vote in votes:
        lines = [
            _statement_line(
                lk,
                data["statements"][lk["statement_id"]],
                data["cues"].get(lk["link_id"]),
                meeting,
                data["reasons"].get(lk["statement_id"]),
            )
            for lk in member_links
            if lk["ms_code"] == vote["ms_code"] and lk["statement_id"] in data["statements"]
        ]
        rows.append(_country_row(vote, lines))
    return html.Div(
        [_card_header(event, data["record"]), html.Div(rows, className="sc-rows")],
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
        "vote. Statements in other languages are shown in the official English interpretation.",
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
    meetings = _dev_meetings(_inputs_stamp())
    offered = {e["meeting"] for e in meetings}
    # Anything not offered (a train or test meeting, a typo) falls back to the default.
    if meeting not in offered:
        meeting = MEETING if MEETING in offered or not offered else meetings[-1]["meeting"]
    data = _load_meeting(meeting, _inputs_stamp())
    if data is None:
        return html.Div(
            [
                html.H1("Security Council: statements on votes"),
                html.P(
                    f"Prototype data for {meeting} not found in {DATA_DIR}. Run the pipeline in "
                    "notebooks/Simon/sc (see its README).",
                    className="sc-banner",
                ),
            ],
            className="sc-page",
        )
    record = data["record"]
    agenda = data["events"][0].get("agenda") or ""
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
