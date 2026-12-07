"""Builds the vote events of each meeting, the SC resolutions, and a report of the checks.

Combines the catalogue (catalog.py: drafts, voting data, speech index) with the meeting record
(record.py on paragraphs.py output). SOURCES.md says which field comes from where.

    uv run python -m sc.ingest.count

Output: `vote_events` (schema.VoteEvent, the votes inside), the SC rows of `resolutions`
(schema.Resolution), count_report.md (see README.md / SOURCES.md). count.py owns these documents
whole.
"""

from __future__ import annotations

import hashlib
import statistics
from collections import Counter, defaultdict
from datetime import date

from sc.common import (
    COUNT_REPORT,
    PERMANENT_MEMBERS,
    council_year,
    natural_key,
    now,
    to_date,
    vote_event_id,
)
from sc.db import (
    CATALOG_DRAFTS,
    CATALOG_SPEECHES,
    CATALOG_VOTES,
    MEETINGS,
    RESOLUTIONS,
    VOTE_EVENTS,
    db,
    save,
)
from sc.ingest.countries import CountryTable, same_country
from sc.ingest.record import LABEL_VOTE, load_records
from sc.splitter import body_start, split_sentences

# Reason model, step 2: published reason sentences needed for a lower 95 % bound >= 95 % precision.
NEEDED = "~60 if none are wrong, ~125 at 98 % observed precision, ~310 at 97 %"


def n_sentences(text: str, speaker: str | None = None) -> int:
    """Returns the number of sentences as in the reason model's table (speaker prefix removed)."""
    return len(split_sentences(text, body_start(text, speaker)))


def by(rows: list[dict], key) -> dict:
    """Groups rows by every key that `key(row)` returns."""
    out = defaultdict(list)
    for r in rows:
        for k in key(r):
            out[k].append(r)
    return out


def _votes(
    ev: dict, members: list[str], cv: dict | None, names: CountryTable, flags: list
) -> tuple[dict[str, str], str]:
    """Returns the votes of an event (ISO3 -> vote) and their source.

    The catalogue's voting data if it exists, else the roll call of the record (a member on the
    cover page but in no list did not vote: X). When the two differ and the roll call gives the
    result the President announced, the roll call wins: the catalogue's country votes can be wrong
    (resolution 2838 (2026): all 15 "Y", but its own totals and the record say 13-0-2).
    """
    record = {}
    for label, voters in ev["lists"].items():
        if label not in LABEL_VOTE:
            flags.append(f"unknown_vote_label {label}")
        for name in voters:
            if code := names.iso(name):
                record[code] = LABEL_VOTE.get(label, "?")
            else:
                flags.append(f"voter_without_code {name}")
    if ev["lists"]:
        record |= {c: "X" for c in map(names.iso, members) if c and c not in record}
    if not cv:
        return record, "record"
    catalogue = {v["ms_code"]: v["ms_vote"] for v in cv["votes"]}
    if catalogue == record:
        return catalogue, "catalogue"
    flags.append("record_roll_call_differs_from_catalogue")
    tally = Counter(record.values())
    if record and ev["announced"] == (tally["Y"], tally["N"], tally["A"]):
        # An error in the library's data: logged with its own code in the flagged list.
        wrong = Counter(catalogue.values())
        flags.append(
            f"catalogue_votes_wrong undl_id={cv['_id']} catalogue="
            f"{wrong['Y']}-{wrong['N']}-{wrong['A']} record={tally['Y']}-{tally['N']}-{tally['A']}"
        )
        return record, "record"
    return catalogue, "catalogue"


def _check_outcome(ev: dict, cat: dict | None, totals: tuple, flags: list) -> None:
    """Adds a flag for every disagreement between the record and the catalogue."""
    if cat and cat["resolution"] != ev["resolution"]:
        flags.append(f"resolution_differs record={ev['resolution']} catalogue={cat['resolution']}")
    if cat and cat["vetoed"] != (ev["outcome"] == "vetoed"):
        # The catalogue marks any draft with a permanent member's "no" as vetoed, also when it had
        # fewer than 9 votes in favour and failed anyway (S/2026/870). The record's outcome stands.
        under_9 = cat["vetoed"] and ev["outcome"] == "failed" and totals[0] < 9
        flags.append(
            "catalogue_veto_but_under_9_votes" if under_9 else "veto_disagrees_with_catalogue"
        )
    if ev["event_type"] in ("draft", "amendment") and not cat:
        flags.append("draft_not_in_catalogue")


def issue(flag: str) -> dict:
    """Turns a check result 'code detail…' into {code, detail}."""
    code, _, detail = flag.partition(" ")
    return {"code": code, "detail": detail or None}


def sponsors(cat: dict) -> list[dict]:
    """Returns Janic's Sponsor rows for the 710 names of a draft. No country matching here: the
    GA job's sponsor matching fills `country_code` and `sponsor_type` later."""
    return [
        {"sponsor": name, "country_code": None, "sponsor_type": None, "sponsor_kind": None,
         "source_field": "710", "draft_symbol": cat["draft"], "draft_undl_id": cat["_id"],
         "link_method": None, "note": None}
        for name in cat["sponsors"]
    ]  # fmt: skip


def merge_event(
    ev: dict, meeting: dict, members: list[str], drafts: dict, votes: dict, names: CountryTable
) -> tuple[dict, dict]:
    """Merges an event of the record with its catalogue entries.

    Args:
        ev: A vote event from record.read_record(), with `seq` added.
        meeting: The meeting document.
        members: The Council members of the meeting, as printed on the cover.
        drafts: Catalogue drafts and amendments of the meeting, by draft symbol.
        votes: Catalogue voting records of the meeting, by draft symbol.
        names: The reviewed country names (countries.CountryTable).

    Returns:
        The vote_events document and the counts for the report (not stored: computed on read).
    """
    flags = list(ev["flags"])
    cat = drafts.get(ev["draft"])  # catalogue draft or amendment, if the symbol is known
    cv = votes.get(ev["draft"])  # catalogue voting data of this draft at this meeting

    votes, vote_source = _votes(ev, members, cv, names, flags)
    tally = Counter(votes.values())
    totals = (tally["Y"], tally["N"], tally["A"])
    if ev["announced"] and ev["announced"] != totals:
        flags.append(f"totals_mismatch announced={ev['announced']} votes={totals}")
    if votes and len(votes) != 15:
        flags.append(f"voter_count {len(votes)}")

    _check_outcome(ev, cat, totals, flags)
    vetoed_by = sorted(c for c, v in votes.items() if v == "N" and c in PERMANENT_MEMBERS)
    if ev["outcome"] == "vetoed" and not vetoed_by:
        flags.append("veto_without_permanent_no")

    before, after = ev["before"], ev["after"]
    if before and not ev["before_announced"]:
        flags.append("before_block_unannounced")
    symbol = meeting["_id"]
    doc = {
        "_id": vote_event_id(symbol, ev["seq"]),
        "source_dataset": "SC",
        "body": "SC",
        "session": None,
        "meeting": symbol,
        "seq": ev["seq"],
        "date": meeting["date"],
        "event_type": cat["event_type"] if cat else ev["event_type"],
        "draft": ev["draft"],
        "amended_draft": (cat or {}).get("amended_draft"),
        "resolution": (cat or {}).get("resolution") or ev["resolution"],
        "undl_id": cv["_id"] if cv else None,  # catalogue voting record, as in the library
        "outcome": ev["outcome"],
        "title": (cat or {}).get("description"),
        "agenda_title": (cat or {}).get("agenda"),
        "modality": "Vote, recorded" if votes else "Without a vote",
        "vote_note": (cv or {}).get("vote_note") or (cat or {}).get("outcome_note"),
        "total_yes": totals[0] if votes else None,
        "total_no": totals[1] if votes else None,
        "total_abstentions": totals[2] if votes else None,
        "total_non_voting": tally["X"] if votes else None,
        "total_ms": len(votes) or None,
        "votes": votes,
        "vote_source": vote_source,
        "vetoed_by": vetoed_by if ev["outcome"] == "vetoed" else [],
        "cluster": f"{symbol}#c{ev['cluster'] + 1}",
        "position": {
            "page": ev["first_page"],
            "paragraph": ev["first_para"],
            "last_paragraph": ev["last_para"],
        },  # fmt: skip
        "before_announced": bool(before) and ev["before_announced"],
        "issues": [issue(f) for f in flags],
    }
    if cat and cat["sponsors"]:
        doc["derived"] = {"sponsors": sponsors(cat), "sponsors_from": cat["updated"]}
    doc["source_updated_at"] = cv["updated"] if cv else None
    doc["inserted_at"] = now()
    codes = {names.iso(m) for m in members} - {None}

    def is_member(s: dict) -> bool:
        return names.iso(s["affiliation"]) in codes

    mem_after = [s for s in after if is_member(s)]
    stats = {
        "year": council_year(meeting["date"]),
        "cluster_size": ev["cluster_size"],
        "n_statements_before": sum(map(is_member, before)),
        "n_statements_after": len(mem_after),
        "n_nonmember_statements": sum(not is_member(s) for s in before + after),
        "n_president_national": sum(s["national"] for s in before + after),
        "n_sentences_after": sum(n_sentences(s["text"], s["speaker"]) for s in mem_after),
        "speakers_before": [s["affiliation"] for s in before],
        "speakers_after": [s["affiliation"] for s in after],
    }
    return doc, stats


def resolution_docs(cat_votes: list[dict], drafts: list[dict], events: list[dict]) -> list[dict]:
    """Returns the SC rows of `resolutions`: one per catalogue voting record of a resolution.

    The votes stay in vote_events (one source, D4). A resolution whose meeting record has not been
    parsed has no vote event, so it keeps its own `votes`.
    """
    draft_of = {d["resolution"]: d["draft"] for d in drafts if d["resolution"]}
    event_of = {e["undl_id"]: e["_id"] for e in events if e["undl_id"]}
    at = now()
    out = []
    for v in cat_votes:
        if not v["resolution"]:
            continue  # a failed draft: only a vote event
        title = v["description"]
        doc = {
            "_id": v["_id"],
            "source_dataset": "SC",
            "resolution": v["resolution"],
            "title": title,
            "title_md5": hashlib.md5(title.encode("utf-8")).hexdigest() if title else None,
            "date": to_date(v["date"]),
            "session": None,
            "session_label": None,
            "modality": "Without a vote"
            if (v["modality"] or "").lower().startswith("without")
            else "Vote, recorded",
            "meeting": v["meeting"],
            "draft": draft_of.get(v["resolution"], v["draft"]),
            "committee_report": None,
            "amended_draft": None,
            "related_documents": None,
            "agenda_title": v["agenda"],
            "subjects": None,
            "subject_strings": None,
            "vote_note": v["vote_note"],
            **{
                k: v[k]
                for k in (
                    "total_yes",
                    "total_no",
                    "total_abstentions",
                    "total_non_voting",
                    "total_ms",
                )
            },  # fmt: skip
            "vote_event_id": event_of.get(v["_id"]),
            "issues": []
            if v["_id"] in event_of
            else [{"code": "no_vote_event", "detail": v["meeting"]}],  # fmt: skip
            "source_updated_at": v["updated"],
            "inserted_at": at,
        }
        if doc["vote_event_id"] is None:
            doc["votes"] = {x["ms_code"]: x["ms_vote"] for x in v["votes"]}
        out.append(doc)
    return sorted(out, key=lambda d: natural_key(d["resolution"]))


def speech_index_diff(record: dict, speeches: list[dict]) -> tuple[set[str], set[str]]:
    """Compares the speech index with the speaker headings, for members other than the President.

    The index lists the President in some meetings only, and briefers have no country in the
    record.

    Returns:
        The members the index lists but the record lacks, and the reverse.
    """
    president = record["president"]
    others = [x for x in record["members"] if not (president and same_country(x, president))]
    index_aff = [s["affiliation"] for s in speeches if s["affiliation"]]
    if not index_aff:  # the index has not catalogued this meeting yet: nothing to compare
        return set(), set()
    indexed = {x for x in others if any(same_country(a, x) for a in index_aff)}
    spoke = {x for x in others if any(same_country(a, x) for a in record["speakers"])}
    return indexed - spoke, spoke - indexed


def count_meeting(
    meeting: dict,
    record: dict,
    drafts: list[dict],
    votes: list[dict],
    speeches: list[dict],
    names: CountryTable,
) -> tuple[list[dict], list[dict], dict]:
    """Builds the vote events of one meeting.

    Args:
        meeting: The meeting document.
        record: The result of record.read_record() for the meeting.
        drafts: Catalogue drafts and amendments linked to the meeting.
        votes: Catalogue voting records linked to the meeting.
        speeches: Speech-index entries of the meeting.
        names: The reviewed country names (countries.CountryTable).

    Returns:
        The vote_events documents, their counts for the report and a QA summary of the meeting.
    """
    by_draft = {d["draft"]: d for d in drafts}
    # The voting data has its own draft link (993), which is sometimes wrong (resolution 2783 points
    # to S/2025/435, the ICJ draft). The resolution is safer: draft record -> resolution.
    draft_of = {d["resolution"]: d["draft"] for d in drafts if d["resolution"]}
    by_vote = {draft_of.get(v["resolution"], v["draft"]): v for v in votes}

    events, stats = [], []
    for seq, ev in enumerate(record["events"], 1):
        doc, st = merge_event(
            {**ev, "seq": seq}, meeting, record["members"], by_draft, by_vote, names
        )
        events.append(doc)
        stats.append(st)
    found = {e["draft"] for e in events}
    not_in_record, not_in_index = speech_index_diff(record, speeches)
    qa = {
        "symbol": meeting["_id"],
        "year": council_year(meeting["date"]),
        "meeting_type": meeting.get("meeting_type"),
        "n_events": len(record["events"]),
        "n_unattached": len(record["unattached"]),
        "catalogue_only_drafts": sorted(set(by_draft) - found, key=natural_key),
        "catalogue_only_votes": sorted({v or "?" for v in by_vote} - found, key=natural_key),
        "index_not_in_record": sorted(not_in_record),
        "record_not_in_index": sorted(not_in_index),
        "n_indexed": len(speeches),
        "near_misses": record["near_misses"],
    }
    return events, stats, qa


def report_row(doc: dict, stats: dict) -> dict:
    """Returns the flat row that report() reads: the document plus its counts."""
    flags = [f"{i['code']} {i['detail']}" if i["detail"] else i["code"] for i in doc["issues"]]
    return {**doc, **stats, "event_id": doc["_id"], "parse_flags": flags}


def main() -> None:
    """Writes vote_events, the SC resolutions and count_report.md."""
    meetings = {
        m["_id"]: {"symbol": m["_id"], "year": council_year(m["date"]),
                   "status": m["sources"]["ods"]["status"],
                   "provisional": m["sources"]["ods"].get("provisional"),
                   "meeting_type": m["meeting_type"]}
        for m in db()[MEETINGS].find()
    }  # fmt: skip
    cat_votes = list(db()[CATALOG_VOTES].find())
    cat_drafts = list(db()[CATALOG_DRAFTS].find())
    drafts_at = by(cat_drafts, lambda d: d["meetings"])
    votes_at = by(cat_votes, lambda v: [v["meeting"]])
    speeches_at = by(db()[CATALOG_SPEECHES].find(), lambda s: [s["meeting"]])
    names = CountryTable()

    events, rows, per_meeting = [], [], []
    for meeting, record in load_records():
        sym = meeting["_id"]
        docs, stats, qa = count_meeting(
            meeting, record, drafts_at[sym], votes_at[sym], speeches_at[sym], names
        )
        events += docs
        rows += [report_row(d, st) for d, st in zip(docs, stats)]
        per_meeting.append(qa)

    resolutions = resolution_docs(cat_votes, cat_drafts, events)
    sc = {"source_dataset": "SC"}
    save(VOTE_EVENTS, events, keep=("inserted_at",), scope=sc)
    save(RESOLUTIONS, resolutions, keep=("inserted_at",), scope=sc)
    COUNT_REPORT.write_text(report(meetings, per_meeting, rows), encoding="utf-8")
    n_votes = sum(len(e["votes"]) for e in events)
    print(f"{len(events)} vote events, {n_votes} country votes from {len(per_meeting)} records; "
          f"{len(resolutions)} resolutions "
          f"({sum('votes' in r for r in resolutions)} without a vote event)")  # fmt: skip
    print(f"-> {COUNT_REPORT}")


def table(header: list[str], rows: list[list]) -> list[str]:
    """Returns the lines of a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def per_year(years: list[int], rows: list[dict], columns: dict) -> list[str]:
    """Returns a Markdown table with one line per year; `columns` maps a header to f(rows)."""
    body = [[y] + [f([r for r in rows if r["year"] == y]) for f in columns.values()] for y in years]
    return table(["Year", *columns], body)


def total(field):
    """Returns a column function that sums `field` over the rows."""
    return lambda rows: sum(r[field] or 0 for r in rows)


def count(pred):
    """Returns a column function that counts the rows where `pred` is true."""
    return lambda rows: sum(bool(pred(r)) for r in rows)


def median_after_per_cluster(rows: list[dict]) -> str:
    """Returns the median number of member statements after the vote, per cluster of votes."""
    per_cluster = Counter()
    for r in rows:
        per_cluster[r["cluster"]] += r["n_statements_after"]
    return f"{statistics.median(per_cluster.values()) if per_cluster else 0:g}"


def bullet_list(per_meeting: list[dict], key: str) -> str:
    """Returns a Markdown sub-list of the meetings where list `key` is not empty."""
    return "".join(f"\n  - {p['symbol']}: {', '.join(p[key])}" for p in per_meeting if p[key])


def report(meetings: dict, per_meeting: list[dict], ev: list[dict]) -> str:
    """Returns the Markdown text of count_report.md."""
    years = sorted({m["year"] for m in meetings.values()})
    drafts = [e for e in ev if e["event_type"] == "draft"]
    with_votes = [p for p in per_meeting if p["n_events"]]
    test = [e for e in ev if e["year"] == 81]
    n_cat = sum(e["vote_source"] == "catalogue" for e in ev)
    diff = [p for p in per_meeting if p["index_not_in_record"] or p["record_not_in_index"]]
    flagged = [e for e in ev if e["parse_flags"]]

    out = ["# SC vote events: count report (Execution step 1)", ""]
    out.append(
        f"Generated {date.today().isoformat()} by `notebooks/Simon/sc/ingest/count.py`. "
        "Counts cover **only the records fetched so far** (first table), not yet the whole of "
        "years 80–81. "
        "Where each number comes from: `SOURCES.md`."
    )

    out += ["", "## Records", ""]
    rows = [{**m, **next((p for p in per_meeting if p["symbol"] == m["symbol"]), {})}
            for m in meetings.values()]  # fmt: skip
    out += per_year(years, rows, {
        "Fetched": len,
        "Downloaded": count(lambda r: r.get("status") == "downloaded"),
        "Missing/error": count(lambda r: r.get("status") in ("missing", "error")),
        "Provisional": count(lambda r: r.get("provisional")),
        "Communiqué": count(lambda r: r.get("meeting_type") == "private"),
        "With ≥1 vote": count(lambda r: r.get("n_events")),
    })  # fmt: skip

    out += ["", "## Vote events", ""]
    out += per_year(years, ev, {
        "Events": len,
        "Drafts": count(lambda e: e["event_type"] == "draft"),
        "Amendments": count(lambda e: e["event_type"] == "amendment"),
        "Procedural": count(lambda e: e["event_type"] == "procedural"),
        "Other": count(lambda e: e["event_type"] == "other"),
    })  # fmt: skip
    out += ["", "Draft resolutions:", ""]
    out += per_year(years, drafts, {
        "Voted": len,
        "Adopted": count(lambda e: e["outcome"] == "adopted"),
        "unanimous": count(lambda e: e["total_no"] == 0 and e["total_abstentions"] == 0),
        "with abstentions": count(lambda e: e["total_abstentions"]),
        "with votes against": count(lambda e: e["total_no"]),
        "Failed": count(lambda e: e["outcome"] == "failed"),
        "Vetoed": count(lambda e: e["outcome"] == "vetoed"),
    })  # fmt: skip

    out += ["", "## Statements around the votes", ""]
    out.append(
        "Council members (the President's national statements included) in the blocks before/after "
        'each cluster of votes; non-members counted separately. "Not attached": speaker turns in '
        "meetings with a vote that fall outside any block (debate, briefings)."
    )
    out += [""] + per_year(years, ev, {
        "Before (members)": total("n_statements_before"),
        "After (members)": total("n_statements_after"),
        "Median after/cluster": median_after_per_cluster,
        "Non-member": total("n_nonmember_statements"),
        "President national": total("n_president_national"),
        "Sentences after (members)": total("n_sentences_after"),
    })  # fmt: skip
    out.append(f"\nNot attached to a vote: {sum(p['n_unattached'] for p in with_votes)} turns.")

    draft_clusters = {e["cluster"] for e in ev if e["event_type"] == "draft"}
    test_scope = [e for e in test if e["cluster"] in draft_clusters]
    out += ["", "## Go/no-go numbers", ""]
    out += [
        "Scope: **draft votes** (what the app shows and the plan evaluates). Amendment and "
        "procedural votes are kept as scaffolding: they separate the roll calls and keep "
        "statements about them off the draft. Statements of a cluster that contains a draft vote "
        "count for the draft.",
        "",
        f"- Needed for the test set (Reason model, step 2): {NEEDED} published reason sentences.",
        f"- Year 81, draft votes: {sum(e['event_type'] == 'draft' for e in test)} drafts, "
        f"{total('n_statements_after')(test_scope)} member statements after the vote "
        f"({total('n_sentences_after')(test_scope)} sentences), "
        f"{total('n_statements_before')(test_scope)} before.",
        f"- Year 81, all kinds of vote: {len(test)} vote events, "
        f"{total('n_statements_after')(test)} member statements after the vote "
        f"({total('n_sentences_after')(test)} sentences), "
        f"{total('n_statements_before')(test)} before.",
        "- How many sentences state a reason is unknown until the pilot labelling (step 6): "
        "this is the pool, not the yield.",
    ]

    out += ["", "## Record vs catalogue", ""]
    out += [
        f"- Votes from catalogue voting data: {n_cat} events; from the record's roll call only: "
        f"{len(ev) - n_cat} (amendments, procedural motions, drafts without voting data).",
        "- Catalogue drafts linked to a fetched meeting but not voted in its record: "
        f"{sum(len(p['catalogue_only_drafts']) for p in per_meeting)}"
        + bullet_list(per_meeting, "catalogue_only_drafts"),
        "- Catalogue voting records for a fetched meeting with no matching vote in the record: "
        f"{sum(len(p['catalogue_only_votes']) for p in per_meeting)}"
        + bullet_list(per_meeting, "catalogue_only_votes"),
        "- Speech index vs speaker headings (Council members other than the President): "
        f"{sum(p['n_indexed'] > 0 for p in per_meeting)} records indexed "
        f"({sum(p['n_indexed'] == 0 and p['meeting_type'] == 'public' for p in per_meeting)} "
        "verbatim records not catalogued in the index yet), "
        f"{len(diff)} with differences.",
    ]
    if diff:
        out += [""] + table(
            ["Record", "In index, not in record", "In record, not in index"],
            [[p["symbol"], ", ".join(p["index_not_in_record"]), ", ".join(p["record_not_in_index"])]
             for p in diff],
        )  # fmt: skip

    out += ["", f"## Flagged events ({len(flagged)})", ""]
    out += table(
        ["Event", "Type", "Draft", "Outcome", "Flags"],
        [[e["event_id"], e["event_type"], e["draft"], e["outcome"], "; ".join(e["parse_flags"])]
         for e in flagged],
    ) if flagged else ["None."]  # fmt: skip

    near = [{**n, "symbol": p["symbol"]} for p in per_meeting for n in p["near_misses"]]
    out += ["", f"## Near misses of the fixed words ({len(near)})", ""]
    out.append(
        "Paragraphs with the loose words of a rule (`record.NEAR_MISS`) that the rule does not "
        "match. Most are other uses of the words; a new variant of the wording goes into the rule. "
        "At most 10 per rule are listed."
    )
    for rule in dict.fromkeys(n["rule"] for n in near):
        hits = [n for n in near if n["rule"] == rule]
        out += ["", f"**{rule}** ({len(hits)})", ""]
        out += [f"- {n['symbol']} ¶{n['para']}: …{n['text']}…" for n in hits[:10]]

    out += ["", "## All events", ""]
    out += table(
        ["Event", "Type", "Draft", "Resolution", "Outcome", "Y-N-A", "Votes from", "Before",
         "After", "Speakers after"],
        [[e["event_id"], e["event_type"], e["draft"] or "", e["resolution"] or "", e["outcome"],
          "—" if e["total_yes"] is None else
          f"{e['total_yes']}-{e['total_no']}-{e['total_abstentions']}",
          e["vote_source"], e["n_statements_before"], e["n_statements_after"],
          ", ".join(a or "?" for a in e["speakers_after"])] for e in ev],
    )  # fmt: skip
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
