"""Cross-checks of the SC data: one read-only pass over MongoDB, after the jobs.

The jobs (sc/ingest, sc/reason) write the data and stop on errors that would damage it (guards:
delete limits, id and hash checks). This module finds what is missing, what two sources tell
differently, what points to the wrong place and what is stale. It reads only MongoDB: it does not
run the parser again, so it checks the stored data, not the code that made it. What the record
printed is stored for this purpose (`vote_events.evidence`, `sc_meeting_pages.margin`).

    uv run python -m sc.check             # from notebooks/Simon, after the jobs
    uv run python -m sc.check --strict    # exit code 1 also for warnings

Output:
- `sc_check_findings`  one document per finding (replaced on every run): code, severity,
                       collection, doc_id, detail, accepted
- `sc_check_runs`      one summary per run (counts by code)
- check_report.md      the findings by code, for people (DATA_DIR)
- check_findings.csv   the same findings as `sc_check_findings`, one row each, with the meeting,
                       a link to its record and the meaning of the code (DATA_DIR)

Severity: `error` = data is lost or in the wrong place, or a reference is broken; `warn` = a person
must look (two sources differ); `info` = known and harmless, listed for completeness. The exit code
is 1 if an error is not in ACCEPTED. The `issues` that the jobs write on the documents are part of
the report (source `issues`), with the severity in ISSUE_SEVERITY.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

from sc.common import DATA_DIR, docs_url, now
from sc.db import (
    CATALOG_DRAFTS,
    CATALOG_SPEECHES,
    CATALOG_VOTES,
    CHECK_FINDINGS,
    CHECK_RUNS,
    COUNTRY_NAMES,
    JOB_RUNS,
    MEETING_PAGES,
    MEETING_PARAGRAPHS,
    MEETINGS,
    REASON_LABELS,
    REASON_SENTENCES,
    REASON_VERSIONS,
    RESOLUTIONS,
    STATEMENTS,
    VOTE_EVENTS,
    db,
)
from sc.ingest.countries import CountryTable, country_key

CHECK_REPORT = DATA_DIR / "check_report.md"
CHECK_CSV = DATA_DIR / "check_findings.csv"
LISTED = 30  # findings listed per code in the report

# code -> (severity, what it means). The codes of this module.
CODES = {
    # completeness
    "members_not_15": ("error", "A public meeting does not have 15 Council members."),
    "members_differ_from_year": (
        "error",
        "The members of a meeting are not the Council of that year (from the catalogue's voting "
        "data).",
    ),
    "year_membership_unclear": (
        "warn",
        "The catalogue's voting data of a year does not give exactly 15 members.",
    ),
    "meeting_type_differs_from_cover": (
        "error",
        "meeting_type does not agree with the cover page (communiqué or not).",
    ),
    "public_meeting_without_statements": (
        "warn",
        "A downloaded public meeting has no statements.",
    ),
    "meeting_not_parsed": ("error", "A downloaded meeting has no paragraphs."),
    "text_without_statement": (
        "error",
        "A body paragraph after the first statement belongs to no statement (lost text).",
    ),
    "short_text_without_statement": (
        "info",
        "A short paragraph (under 25 words) belongs to no statement: 'The agenda was adopted.'",
    ),
    "margin_text_kept": (
        "warn",
        "A block in the header/footer zone was kept as text: check that it is body text.",
    ),
    "running_header_kept": (
        "error",
        "A running header (symbol and date) was kept as text: it is now inside a statement.",
    ),
    "margin_not_logged": ("info", "paragraphs.py has not logged the margin blocks of a meeting."),
    "catalogue_vote_without_event": (
        "error",
        "A catalogue voting record (B23) of a parsed meeting has no vote event.",
    ),
    "catalogue_vote_meeting_not_parsed": (
        "warn",
        "A catalogue voting record (B23) is for a meeting that is not parsed (PDF missing).",
    ),
    "catalogue_draft_without_event": (
        "error",
        "A catalogue draft that was adopted or vetoed has no vote event in a parsed meeting.",
    ),
    "meeting_unknown": (
        "warn",
        "The catalogue names a meeting that is not in `meetings`.",
    ),
    "meeting_number_gap": (
        "warn",
        "No meeting has this number, but meetings before and after it are stored: the catalogue "
        "does not list it.",
    ),
    # agreement of sources
    "announced_differs_from_votes": (
        "error",
        "The result the President announced is not the totals of the stored votes.",
    ),
    "roll_call_differs_from_votes": (
        "warn",
        "The record's roll call and the stored votes differ (stored votes from the catalogue).",
    ),
    "roll_call_differs_from_record_votes": (
        "error",
        "The stored votes come from the roll call but do not equal it.",
    ),
    "roll_call_name_unmapped": ("error", "A name in a roll call has no ISO3 code."),
    "roll_call_name_twice": ("error", "A country is in two lists of one roll call."),
    "roll_call_voter_not_member": (
        "error",
        "A voter in a roll call is not a member of the meeting.",
    ),
    "merge_unresolved": (
        "error",
        "The catalogue and the record give different values for a field of a vote event and no "
        "rule decides (`merge` = unresolved). The catalogue's value is stored: a person decides. "
        "The issue `<field>_differ(s)` of the event gives both values.",
    ),
    "resolution_totals_differ": (
        "warn",
        "A resolution's totals differ from its vote event's totals (count.py copies them: the "
        "resolutions are older than the vote events).",
    ),
    "resolution_link_broken": (
        "error",
        "A resolution's vote_event_id is missing or names another resolution.",
    ),
    "resolution_on_two_events": ("error", "Two vote events give the same resolution."),
    "speech_index_speaker_missing": (
        "warn",
        "The library's speech index lists a country at a meeting, but no statement of the record "
        "is from it (a speaker heading read wrong?).",
    ),
    "speech_index_country_differs": (
        "info",
        "The speech index gives the speaker another country than the record's heading; the record "
        "is used (the index has errors such as Slovakia for Slovenia).",
    ),
    "speech_index_in_capacity": (
        "info",
        "The speech index gives a country and a capacity (Committee Chair); the record prints the "
        "speaker without a country, so the statement counts for no country.",
    ),
    # references
    "statement_meeting_missing": ("error", "A statement names a meeting that does not exist."),
    "vote_event_meeting_missing": ("error", "A vote event names a meeting that does not exist."),
    "statement_record_stale": (
        "error",
        "A statement was cut from another version of the record than the stored one.",
    ),
    "link_event_missing": ("error", "A link names a vote event that does not exist."),
    "link_event_differs": (
        "error",
        "A link's draft or meeting is not the one of its vote event (ids moved?).",
    ),
    "stated_vote_without_link": (
        "error",
        "A stated vote names a vote event that the statement is not linked to.",
    ),
    "stated_vote_non_member": ("error", "A stated vote is on a statement of a non-member."),
    "stated_vote_differs": (
        "warn",
        "A stated vote does not agree with the recorded vote of the speaker's country.",
    ),
    "reason_score_stale": (
        "error",
        "Reason scores were made for another text or sentence cut of the statement.",
    ),
    "frozen_table_differs": (
        "error",
        "A frozen sentence table no longer matches the statements (labels point to wrong text).",
    ),
    "label_sentence_missing": (
        "error",
        "A label names a sentence that is not in its frozen sentence table.",
    ),
    # staleness
    "job_stale": ("error", "A job ran before a job whose output it reads: run it again."),
    "job_never_recorded": ("info", "A job has no run record yet (it ran before records existed)."),
}

# Severity of the `issues` that the jobs write on the documents (default: warn).
ISSUE_SEVERITY = {
    "totals_mismatch": "error",
    "voter_count": "error",
    "voter_without_code": "error",
    "unknown_vote_label": "error",
    "no_outcome": "error",
    "veto_without_permanent_no": "error",
    "national_without_country": "error",
    "affiliation_unmapped": "warn",
    "affiliation_from_floor": "info",
    "pdf_missing": "warn",  # usually not yet published ("Work in progress"); check it later
    "group_tag": "info",
    "before_block_unannounced": "info",
    # count.py: the catalogue and the record differ (SOURCES.md, "Merge status")
    "votes_differ": "warn",
    "outcome_differs": "warn",
    "event_type_differs": "warn",
    "resolution_differs": "warn",
}

# Findings a person has looked at and accepted: (code, doc_id) -> reason. An accepted finding stays
# in the report but does not change the exit code. Add only after a review.
ACCEPTED: dict[tuple[str, str], str] = {
    ("margin_text_kept", "S/PV.9841"): "p. 24: body text low on the page; checked 2026-12-07",
    ("margin_text_kept", "S/PV.10057"): "p. 21: body text low on the page; checked 2026-12-07",
}

# Which jobs read the output of which (sc/README.md, order of the jobs).
READS = {
    "paragraphs": ["fetch"],
    "countries": ["paragraphs", "catalog"],
    "count": ["paragraphs", "catalog", "countries"],
    "statements": ["paragraphs", "catalog", "countries"],
    "links": ["count", "statements"],
    "positions": ["links", "count"],
    "predict_dev": ["statements"],
    "predict_test": ["statements"],
}
# A running header: the meeting symbol and a date in one block.
HEADER_LIKE = re.compile(r"^(?=.*\bS/PV\.\d+)(?=.*\b\d{1,2}/\d{1,2}/\d{4}\b)")
CONSISTENT = {"Y": {"Y"}, "N": {"N"}, "A": {"A"}, "not_Y": {"N", "A"}}
LABEL_VOTE = {"in favour": "Y", "against": "N", "abstaining": "A", "abstentions": "A"}


class Findings:
    """Collects findings."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(
        self,
        code: str,
        collection: str,
        doc_id: str,
        detail: str | None = None,
        severity: str | None = None,
        source: str = "check",
    ) -> None:
        sev = severity or CODES[code][0]
        self.rows.append(
            {
                "_id": f"{code}|{collection}|{doc_id}|{len(self.rows)}",
                "code": code,
                "severity": sev,
                "source": source,
                "collection": collection,
                "doc_id": doc_id,
                "detail": detail,
                "accepted": ACCEPTED.get((code, doc_id)),
            }
        )


# ------------------------------------------------------------------------------- loading


def load() -> dict:
    """Reads what the checks need, once."""
    sc = {"source_dataset": "SC"}
    st_fields = [
        "meeting",
        "seq",
        "speaker",
        "position",
        "record_sha256",
        "text_sha256",
        "splitter_version",
        "derived",
        "sentences.stated_votes",
        "sentences.reason_score",
        "sentences.text",
    ]
    return {
        "meetings": {m["_id"]: m for m in db()[MEETINGS].find(sc)},
        "events": {e["_id"]: e for e in db()[VOTE_EVENTS].find(sc)},
        "statements": list(db()[STATEMENTS].find(sc, st_fields)),
        "resolutions": list(db()[RESOLUTIONS].find(sc)),
        "cat_votes": list(db()[CATALOG_VOTES].find()),
        "cat_drafts": list(db()[CATALOG_DRAFTS].find()),
        "speeches": list(
            db()[CATALOG_SPEECHES].find({}, ["meeting", "speaker", "affiliation", "on_behalf"])
        ),
        "names": CountryTable(),
        "pages": {
            p["_id"]: p for p in db()[MEETING_PAGES].find({}, {"pages": {"$slice": 1}, "margin": 1})
        },
        "jobs": {j["_id"]: j for j in db()[JOB_RUNS].find()},
    }


# --------------------------------------------------------------------------- completeness


def check_members(d: dict, f: Findings) -> None:
    """Members: 15 per public meeting, and the Council of the year (catalogue voting data)."""
    by_year: dict[int, Counter] = defaultdict(Counter)
    for v in d["cat_votes"]:
        if v.get("date"):
            by_year[int(v["date"][:4])].update(x["ms_code"] for x in v["votes"] if x["ms_code"])
    council = {}
    for year, c in by_year.items():
        members = {code for code, n in c.items() if n >= max(c.values()) / 2}
        if len(members) == 15:
            council[year] = members
        else:
            f.add("year_membership_unclear", CATALOG_VOTES, str(year), f"{len(members)} members")
    for m in d["meetings"].values():
        if m["meeting_type"] != "public":
            continue
        members = set(m.get("members", []))
        if len(members) != 15:
            f.add("members_not_15", MEETINGS, m["_id"], f"{len(members)}: {sorted(members)}")
        year = m["date"].year
        if year in council and members and members != council[year]:
            f.add(
                "members_differ_from_year",
                MEETINGS,
                m["_id"],
                f"missing {sorted(council[year] - members)}, "
                f"extra {sorted(members - council[year])}",
            )


def check_meetings(d: dict, f: Findings, paragraphs: dict) -> None:
    """Meeting type against the cover page; parsed and with statements."""
    communique = re.compile(r"communiqu[eé]", re.I)
    n_statements = Counter(s["meeting"] for s in d["statements"])
    for sym, m in d["meetings"].items():
        if m["sources"]["ods"]["status"] != "downloaded":
            continue
        page = d["pages"].get(sym)
        if page is None or sym not in paragraphs:
            f.add("meeting_not_parsed", MEETINGS, sym)
            continue
        first = (page.get("pages") or [""])[0][:2500]
        expected = "private" if communique.search(first) else "public"
        if m["meeting_type"] != expected:
            f.add(
                "meeting_type_differs_from_cover",
                MEETINGS,
                sym,
                f"stored {m['meeting_type']}, cover {expected}",
            )
        if m["meeting_type"] == "public" and not n_statements[sym]:
            f.add("public_meeting_without_statements", MEETINGS, sym)
        margin = page.get("margin")
        if margin is None:
            f.add("margin_not_logged", MEETING_PAGES, sym)
        else:
            for b in margin["kept"]:
                header = HEADER_LIKE.search(b["text"])
                code = "running_header_kept" if header else "margin_text_kept"
                f.add(code, MEETING_PAGES, sym, f"p. {b['page']}: {b['text'][:120]}")


def check_text_coverage(d: dict, f: Findings, paragraphs: dict) -> None:
    """Every body paragraph after the first statement is inside a statement."""
    ranges = defaultdict(list)
    for s in d["statements"]:
        ranges[s["meeting"]].append((s["position"]["paragraph"], s["position"]["last_paragraph"]))
    for sym, paras in paragraphs.items():
        rs = ranges.get(sym)
        if not rs:
            continue
        first = min(a for a, _ in rs)
        covered = set()
        for a, b in rs:
            covered.update(range(a, b + 1))
        for p in paras:
            body = (
                p["kind"] == "text"
                and not p["is_footnote"]
                and p["style"] != "italic"
                and not (p["style"] == "bold" and not p["lead_bold"])  # a heading
            )
            if body and p["para"] > first and p["para"] not in covered:
                n_words = len(p["text"].split())
                code = "text_without_statement" if n_words >= 25 else "short_text_without_statement"
                f.add(code, MEETING_PARAGRAPHS, f"{sym}#p{p['para']}", p["text"][:120])


def check_catalogue_coverage(d: dict, f: Findings, parsed: set) -> None:
    """Every catalogue vote and every adopted or vetoed draft has a vote event."""
    events = d["events"].values()
    with_undl = {e["undl_id"] for e in events if e["undl_id"]}
    drafts_at = {(e["meeting"], e["draft"]) for e in events}
    for v in d["cat_votes"]:
        if v["_id"] in with_undl:
            continue
        code = (
            "catalogue_vote_without_event"
            if v["meeting"] in parsed
            else "catalogue_vote_meeting_not_parsed"
        )
        f.add(code, CATALOG_VOTES, v["_id"], f"{v['resolution'] or v['draft']} at {v['meeting']}")
    for c in d["cat_drafts"]:
        if not (c["resolution"] or c["vetoed"]):
            continue
        at = [m for m in c["meetings"] if m in parsed]
        if at and not any((m, c["draft"]) in drafts_at for m in c["meetings"]):
            f.add(
                "catalogue_draft_without_event",
                CATALOG_DRAFTS,
                c["_id"],
                f"{c['draft']} ({c['resolution'] or 'vetoed'}) at {', '.join(at)}",
            )
    named = {m for c in d["cat_drafts"] for m in c["meetings"]}
    named |= {v["meeting"] for v in d["cat_votes"] if v["meeting"]}
    named |= {s["meeting"] for s in d["speeches"]}
    for m in sorted(named - set(d["meetings"])):
        f.add("meeting_unknown", MEETINGS, m)
    # The meetings come only from the catalogue: a meeting that it does not list leaves a gap.
    numbers = {m["meeting_number"] for m in d["meetings"].values()}
    if numbers:
        for n in range(min(numbers), max(numbers)):
            if n not in numbers:
                f.add("meeting_number_gap", MEETINGS, f"S/PV.{n}")


# ------------------------------------------------------------------------------ agreement


def check_votes(d: dict, f: Findings) -> None:
    """The stored votes against what the record printed (`evidence`) and against `resolutions`."""
    names = d["names"]
    for e in d["events"].values():
        ev = e.get("evidence")
        if ev is None:
            continue  # count.py has not run since evidence was added: job_stale reports it
        totals = (e["total_yes"], e["total_no"], e["total_abstentions"])
        if ev["announced"] and tuple(ev["announced"]) != totals:
            f.add(
                "announced_differs_from_votes",
                VOTE_EVENTS,
                e["_id"],
                f"announced {tuple(ev['announced'])}, votes {totals}",
            )
        for field, status in (e.get("merge") or {}).items():
            if status == "unresolved":
                f.add("merge_unresolved", VOTE_EVENTS, e["_id"], field)
        if not ev["roll_call"]:
            continue
        members = set(d["meetings"][e["meeting"]].get("members", []))
        record, seen = {}, Counter()
        for lst in ev["roll_call"]:
            for name in lst["names"]:
                code = names.iso(name)
                if code is None:
                    f.add("roll_call_name_unmapped", VOTE_EVENTS, e["_id"], name)
                    continue
                seen[code] += 1
                record[code] = LABEL_VOTE.get(lst["label"], "?")
                if members and code not in members:
                    f.add("roll_call_voter_not_member", VOTE_EVENTS, e["_id"], code)
        for code, n in seen.items():
            if n > 1:
                f.add("roll_call_name_twice", VOTE_EVENTS, e["_id"], code)
        record |= {c: "X" for c in members if c not in record}
        diff = sorted(
            f"{c}: record {record.get(c)}, stored {e['votes'].get(c)}"
            for c in set(record) | set(e["votes"])
            if record.get(c) != e["votes"].get(c)
        )
        if diff:
            code = (
                "roll_call_differs_from_record_votes"
                if e["vote_source"] == "record"
                else "roll_call_differs_from_votes"
            )
            f.add(code, VOTE_EVENTS, e["_id"], "; ".join(diff))
    by_resolution = defaultdict(list)
    for e in d["events"].values():
        if e["resolution"]:
            by_resolution[e["resolution"]].append(e["_id"])
    for r, ids in by_resolution.items():
        if len(ids) > 1:
            f.add("resolution_on_two_events", VOTE_EVENTS, ids[0], f"{r}: {ids}")
    keys = ("total_yes", "total_no", "total_abstentions")
    for r in d["resolutions"]:
        if r["vote_event_id"] is None:
            continue
        e = d["events"].get(r["vote_event_id"])
        if e is None or e["resolution"] != r["resolution"]:
            f.add(
                "resolution_link_broken",
                RESOLUTIONS,
                r["_id"],
                f"{r['resolution']} -> {r['vote_event_id']}",
            )
        elif tuple(r[k] for k in keys) != tuple(e[k] for k in keys):
            f.add(
                "resolution_totals_differ",
                RESOLUTIONS,
                r["_id"],
                f"{r['resolution']}: catalogue {tuple(r[k] for k in keys)}, "
                f"vote event {tuple(e[k] for k in keys)}",
            )


def check_speech_index(d: dict, f: Findings) -> None:
    """Every country that the speech index lists at a parsed meeting has a statement there."""
    # Index name -> ISO3 by the exact name key ("Czechia. President" -> CZE). A prefix match would
    # make "UN Interim Force in Lebanon. Commander" a Lebanese speaker.
    iso_of = {
        country_key(n): r["iso_code"] for n, r in d["names"].rows.items() if r.get("iso_code")
    }
    spoke, by_surname = defaultdict(set), defaultdict(list)
    for s in d["statements"]:
        spoke[s["meeting"]].add(s["speaker"]["affiliation"])
        if s["speaker"]["name"]:
            by_surname[s["meeting"], s["speaker"]["name"].split()[-1].lower()].append(s)
    index = defaultdict(dict)
    for s in d["speeches"]:
        if "Security Council. President" in (s["on_behalf"] or ""):
            continue  # the presiding country speaks as chair, which has no affiliation
        if s["affiliation"] and (code := iso_of.get(country_key(s["affiliation"]))):
            index[s["meeting"]].setdefault((code, s["affiliation"]), s)
    for sym in sorted(set(index) & set(spoke)):
        for (code, aff), e in sorted(index[sym].items(), key=lambda x: x[0]):
            if code in spoke[sym]:
                continue
            # The index gives "Surname, Given names"; the record prints "Mr. Surname".
            surname = (e.get("speaker") or "").split(",")[0].split()[-1:] or [""]
            same = by_surname.get((sym, surname[0].lower()), [])
            other = next((s for s in same if s["speaker"]["affiliation"]), None)
            if other:
                f.add("speech_index_country_differs", STATEMENTS, other["_id"],
                      f"index {aff}, record {other['speaker']['affiliation']}")  # fmt: skip
            elif same and e.get("on_behalf"):
                f.add("speech_index_in_capacity", STATEMENTS, same[0]["_id"],
                      f"{aff}; {e['on_behalf']}")  # fmt: skip
            else:
                f.add("speech_index_speaker_missing", MEETINGS, sym, f"{code} ({aff})")


# ----------------------------------------------------------------------------- references


def check_statements(d: dict, f: Findings) -> None:
    """Links, stated votes and reason scores point to the right place and are current."""
    meetings, events = d["meetings"], d["events"]
    for e in events.values():
        if e["meeting"] not in meetings:
            f.add("vote_event_meeting_missing", VOTE_EVENTS, e["_id"], e["meeting"])
    for s in d["statements"]:
        m = meetings.get(s["meeting"])
        if m is None:
            f.add("statement_meeting_missing", STATEMENTS, s["_id"], s["meeting"])
            continue
        if s["record_sha256"] != m["sources"]["ods"].get("text_sha256"):
            f.add("statement_record_stale", STATEMENTS, s["_id"])
        derived = s.get("derived") or {}
        linked = set()
        for lk in derived.get("links", []):
            e = events.get(lk["vote_event_id"])
            linked.add(lk["vote_event_id"])
            if e is None:
                f.add("link_event_missing", STATEMENTS, s["_id"], lk["vote_event_id"])
            elif (e["draft"], e["meeting"]) != (lk["symbol"], s["meeting"]):
                f.add(
                    "link_event_differs",
                    STATEMENTS,
                    s["_id"],
                    f"{lk['vote_event_id']}: link {lk['symbol']}, event {e['draft']}",
                )
        country = s["speaker"]["affiliation"]
        for k, sent in enumerate(s["sentences"]):
            for sv in sent.get("stated_votes", []):
                eid = sv["vote_event_id"]
                where = f"{s['_id']}:{k}"
                if eid not in linked:
                    f.add("stated_vote_without_link", STATEMENTS, where, eid)
                    continue
                if country not in m.get("members", []):
                    f.add("stated_vote_non_member", STATEMENTS, where, country)
                    continue
                recorded = events[eid]["votes"].get(country) if eid in events else None
                if recorded and not sv["ambiguous"] and recorded not in CONSISTENT[sv["vote"]]:
                    f.add(
                        "stated_vote_differs",
                        STATEMENTS,
                        where,
                        f"{country} at {eid}: stated {sv['vote']}, recorded {recorded}. "
                        f"{sent['text'][:150]}",
                    )
        run = derived.get("reason_run")
        n_scores = sum("reason_score" in x for x in s["sentences"])
        if run and (
            run["text_sha256"] != s["text_sha256"]
            or run["splitter_version"] != s["splitter_version"]
            or n_scores != len(s["sentences"])
        ):
            f.add(
                "reason_score_stale",
                STATEMENTS,
                s["_id"],
                f"run {run['run']}, {n_scores} scores, {len(s['sentences'])} sentences",
            )


def check_reason_tables(f: Findings) -> None:
    """The frozen sentence tables still match, and every label points into its table."""
    from sc.reason.sentences import check_frozen  # noqa: PLC0415

    ids_of = {}
    for v in db()[REASON_VERSIONS].find({}, ["_id"]):
        problems = check_frozen(v["_id"])
        for problem, n in problems.items():
            f.add("frozen_table_differs", REASON_VERSIONS, str(v["_id"]), f"{problem}: {n}")
        ids_of[v["_id"]] = {
            r["sentence_id"]
            for r in db()[REASON_SENTENCES].find({"version": v["_id"]}, ["sentence_id"])
        }
    missing = Counter()
    for lab in db()[REASON_LABELS].find({}, ["label_set", "sentence_id", "sentences_version"]):
        if lab["sentence_id"] not in ids_of.get(lab.get("sentences_version", 1), set()):
            missing[lab["label_set"]] += 1
    for label_set, n in missing.items():
        f.add("label_sentence_missing", REASON_LABELS, label_set, f"{n} labels")


# ------------------------------------------------------------------------------ staleness


def check_jobs(d: dict, f: Findings) -> None:
    """Each job ran after the jobs whose output it reads."""
    jobs = d["jobs"]
    for job, inputs in READS.items():
        if job not in jobs:
            if not job.startswith("predict"):
                f.add("job_never_recorded", JOB_RUNS, job)
            continue
        for inp in inputs:
            if inp in jobs and jobs[inp]["finished_at"] > jobs[job]["finished_at"]:
                f.add(
                    "job_stale",
                    JOB_RUNS,
                    job,
                    f"{inp} ran at {jobs[inp]['finished_at']:%Y-%m-%d %H:%M}, "
                    f"{job} at {jobs[job]['finished_at']:%Y-%m-%d %H:%M}",
                )


def job_issues(f: Findings) -> None:
    """Adds the `issues` that the jobs wrote on the documents."""
    sc = {"source_dataset": "SC"}
    for name, where in [
        *((n, sc) for n in (MEETINGS, VOTE_EVENTS, STATEMENTS, RESOLUTIONS)),
        (COUNTRY_NAMES, {}),
    ]:
        for doc in db()[name].find({**where, "issues.0": {"$exists": True}}, ["issues"]):
            for i in doc["issues"]:
                sev = ISSUE_SEVERITY.get(i["code"], "warn")
                f.add(i["code"], name, doc["_id"], i["detail"], severity=sev, source="issues")


# --------------------------------------------------------------------------------- output

CSV_FIELDS = [
    "severity", "code", "source", "collection", "doc_id", "meeting", "record_url", "detail",
    "accepted", "meaning",
]  # fmt: skip


def write_csv(rows: list[dict]) -> None:
    """Writes check_findings.csv: one row per finding, errors first."""
    order = {"error": 0, "warn": 1, "info": 2}
    with CHECK_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, CSV_FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (order[r["severity"]], r["code"], r["doc_id"])):
            sym = r["doc_id"].split("#")[0] if r["doc_id"].startswith("S/PV.") else ""
            meaning = CODES.get(r["code"], ("", "Written by a job; see ingest/SOURCES.md."))[1]
            w.writerow(
                {
                    **{k: r[k] for k in CSV_FIELDS[:5]},
                    "meeting": sym,
                    "record_url": docs_url(sym) if sym else "",
                    "detail": r["detail"] or "",
                    "accepted": r["accepted"] or "",
                    "meaning": meaning,
                }
            )


def report(rows: list[dict], at: datetime) -> str:
    """Returns the Markdown of check_report.md."""
    by_code = defaultdict(list)
    for r in rows:
        by_code[r["code"]].append(r)
    order = {"error": 0, "warn": 1, "info": 2}
    codes = sorted(by_code, key=lambda c: (order[by_code[c][0]["severity"]], c))
    open_errors = sum(r["severity"] == "error" and not r["accepted"] for r in rows)
    out = [
        "# SC data: check report",
        "",
        f"Generated {at:%Y-%m-%d %H:%M} UTC by `python -m sc.check` (read-only). "
        f"{len(rows)} findings; **{open_errors} errors not accepted**.",
        "",
        "| Severity | Code | Findings | Accepted | Source | Meaning |",
        "|---|---|---|---|---|---|",
    ]
    for c in codes:
        rs = by_code[c]
        meaning = CODES.get(c, ("", "Written by a job; see ingest/SOURCES.md."))[1]
        out.append(
            f"| {rs[0]['severity']} | `{c}` | {len(rs)} | {sum(bool(r['accepted']) for r in rs)}"
            f" | {rs[0]['source']} | {meaning} |"
        )
    for c in codes:
        rs = by_code[c]
        out += ["", f"## `{c}` ({len(rs)})", ""]
        for r in rs[:LISTED]:
            detail = f": {r['detail']}" if r["detail"] else ""
            acc = f" — accepted: {r['accepted']}" if r["accepted"] else ""
            out.append(f"- {r['collection']} `{r['doc_id']}`{detail}{acc}".replace("\n", " "))
        if len(rs) > LISTED:
            out.append(f"- … and {len(rs) - LISTED} more (collection `{CHECK_FINDINGS}`)")
    return "\n".join(out) + "\n"


def main() -> None:
    """Runs all checks and writes the findings, the run summary and the report."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strict", action="store_true", help="exit code 1 also for warnings")
    args = ap.parse_args()

    d = load()
    paragraphs = defaultdict(list)
    fields = ["symbol", "para", "kind", "style", "lead_bold", "is_footnote", "text"]
    for p in db()[MEETING_PARAGRAPHS].find({}, fields).sort([("symbol", 1), ("para", 1)]):
        paragraphs[p["symbol"]].append(p)
    f = Findings()
    check_members(d, f)
    check_meetings(d, f, paragraphs)
    check_text_coverage(d, f, paragraphs)
    check_catalogue_coverage(d, f, set(paragraphs))
    check_votes(d, f)
    check_speech_index(d, f)
    check_statements(d, f)
    check_reason_tables(f)
    check_jobs(d, f)
    job_issues(f)

    at = now()
    db()[CHECK_FINDINGS].delete_many({})  # the check owns this collection: one run at a time
    if f.rows:
        db()[CHECK_FINDINGS].insert_many(f.rows)
    counts = Counter((r["severity"], r["code"]) for r in f.rows)
    db()[CHECK_RUNS].insert_one(
        {
            "_id": at.isoformat(),
            "at": at,
            "counts": [{"severity": s, "code": c, "n": n} for (s, c), n in sorted(counts.items())],
        }
    )
    CHECK_REPORT.write_text(report(f.rows, at), encoding="utf-8")
    write_csv(f.rows)

    sev = Counter(r["severity"] for r in f.rows if not r["accepted"])
    print(
        f"{len(f.rows)} findings: {sev['error']} errors, {sev['warn']} warnings, "
        f"{sev['info']} info (not accepted)"
    )
    for (s, c), n in sorted(
        counts.items(), key=lambda x: ({"error": 0, "warn": 1}.get(x[0][0], 2), x[0][1])
    ):
        print(f"  {s:5} {c} ({n})")
    print(f"-> {CHECK_REPORT}\n-> {CHECK_CSV}")
    failed = sev["error"] or (args.strict and sev["warn"])
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
