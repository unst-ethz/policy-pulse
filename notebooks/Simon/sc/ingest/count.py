"""Builds the vote events of each meeting, their votes, and a report of the checks.

Combines the catalogue (catalog.py: drafts, voting data, speech index) with the meeting record
(record.py on paragraphs.py output). SOURCES.md says which field comes from where.

    uv run python -m sc.ingest.count

Output: vote_events.jsonl, event_votes.jsonl, count_report.md (see README.md / SOURCES.md).
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from datetime import date

from sc.common import (
    CATALOG_DRAFTS,
    CATALOG_SPEECHES,
    CATALOG_VOTES,
    COUNT_REPORT,
    EVENT_VOTES,
    MEETINGS,
    VOTE_EVENTS,
    natural_key,
    read_jsonl,
    write_jsonl,
)
from sc.ingest.countries import CountryCodes, prefix_match, same_country
from sc.ingest.record import LABEL_VOTE, load_records
from sc.splitter import sentence_texts

# Reason model, step 2: published reason sentences needed for a lower 95 % bound >= 95 % precision.
NEEDED = "~60 if none are wrong, ~125 at 98 % observed precision, ~310 at 97 %"


def n_sentences(text: str, speaker: str | None = None) -> int:
    """Returns the number of sentences as in the reason model's table (speaker prefix removed)."""
    return len(sentence_texts(text, speaker))


def by(rows: list[dict], key) -> dict:
    """Groups rows by every key that `key(row)` returns."""
    out = defaultdict(list)
    for r in rows:
        for k in key(r):
            out[k].append(r)
    return out


def _vote_rows(ev: dict, members: list[str], cv: dict | None, codes, flags: list) -> list[dict]:
    """Returns the votes of an event: catalogue voting data if it exists, else the roll call."""
    record_votes = {}
    for label, names in ev["lists"].items():
        if label not in LABEL_VOTE:
            flags.append(f"label:{label}")
        for n in names:
            m = next((m for m in members if prefix_match(n, m)), n)
            record_votes[m] = LABEL_VOTE.get(label, "?")
    record_votes |= {m: "X" for m in members if m not in record_votes and ev["lists"]}
    record_rows = [(n, codes(n), v) for n, v in record_votes.items()]
    if not cv:
        return [
            {"ms_code": c, "ms_name": n, "ms_vote": v, "permanent_member": c in codes.permanent,
             "source": "record"}
            for n, c, v in record_rows
        ]  # fmt: skip
    if {v["ms_code"]: v["ms_vote"] for v in cv["votes"]} != {c: v for _, c, v in record_rows}:
        flags.append("record_roll_call_differs_from_catalogue")
    return [
        {"ms_code": v["ms_code"], "ms_name": v["ms_name"], "ms_vote": v["ms_vote"],
         "permanent_member": v["permanent"], "source": "catalogue"}
        for v in cv["votes"]
    ]  # fmt: skip


def _check_outcome(ev: dict, cat: dict | None, totals: tuple, flags: list) -> None:
    """Adds a flag for every disagreement between the record and the catalogue."""
    if cat and cat["resolution"] != ev["resolution"]:
        flags.append(f"resolution record={ev['resolution']} catalogue={cat['resolution']}")
    if cat and cat["vetoed"] != (ev["outcome"] == "vetoed"):
        # The catalogue marks any draft with a permanent member's "no" as vetoed, also when it had
        # fewer than 9 votes in favour and failed anyway (S/2026/870). The record's outcome stands.
        under_9 = cat["vetoed"] and ev["outcome"] == "failed" and totals[0] < 9
        flags.append(
            "catalogue_veto_but_under_9_votes" if under_9 else "veto_disagrees_with_catalogue"
        )
    if ev["event_type"] in ("draft", "amendment") and not cat:
        flags.append("draft_not_in_catalogue")


def merge_event(
    ev: dict, meeting: dict, members: list[str], drafts: dict, votes: dict, codes
) -> tuple[dict, list]:
    """Merges an event of the record with its catalogue entries.

    Args:
        ev: A vote event from record.read_record(), with `seq` added.
        meeting: The meeting row from meetings.jsonl.
        members: The Council members of the meeting.
        drafts: Catalogue drafts and amendments of the meeting, by draft symbol.
        votes: Catalogue voting records of the meeting, by draft symbol.
        codes: Country name to ISO3 (countries.CountryCodes).

    Returns:
        The vote_events row and its event_votes rows.
    """
    flags = list(ev["flags"])
    cat = drafts.get(ev["draft"])  # catalogue draft or amendment, if the symbol is known
    cv = votes.get(ev["draft"])  # catalogue voting data of this draft at this meeting

    vote_rows = _vote_rows(ev, members, cv, codes, flags)
    tally = Counter(r["ms_vote"] for r in vote_rows)
    totals = (tally["Y"], tally["N"], tally["A"])
    if ev["announced"] and ev["announced"] != totals:
        flags.append(f"totals_mismatch announced={ev['announced']} votes={totals}")
    if vote_rows and len(vote_rows) != 15:
        flags.append(f"{len(vote_rows)}_voters")

    _check_outcome(ev, cat, totals, flags)
    vetoed_by = sorted(
        r["ms_code"] for r in vote_rows if r["ms_vote"] == "N" and r["permanent_member"]
    )
    if ev["outcome"] == "vetoed" and not vetoed_by:
        flags.append("veto_without_permanent_no")

    before, after = ev["before"], ev["after"]
    if before and not ev["before_announced"]:
        flags.append("before_block_unannounced")
    mem_after = [s for s in after if s["member"]]
    event_id = f"{meeting['symbol']}#{ev['seq']}"
    row = {
        "event_id": event_id,
        "undl_id": cv["undl_id"] if cv else None,  # catalogue voting record, as in the library
        "meeting": meeting["symbol"],
        "event_seq": ev["seq"],
        "date": meeting["date"],
        "year": meeting["year"],
        "event_type": cat["kind"] if cat else ev["event_type"],
        "draft": ev["draft"],
        "amends": (cat or {}).get("amends"),
        "resolution": (cat or {}).get("resolution") or ev["resolution"],
        "outcome": ev["outcome"],
        "description": (cat or {}).get("description"),
        "agenda": (cat or {}).get("agenda"),
        "sponsors": (cat or {}).get("sponsors", []),
        "modality": "Vote" if vote_rows else "Without a vote",
        "total_yes": totals[0] if vote_rows else None,
        "total_no": totals[1] if vote_rows else None,
        "total_abstentions": totals[2] if vote_rows else None,
        "total_non_voting": tally["X"] if vote_rows else None,
        "total_ms": len(vote_rows) or None,
        "vote_note": (cv or {}).get("vote_note")
        or (cat or {}).get("outcome_note")
        or ("Adopted unanimously" if vote_rows and totals == (len(vote_rows), 0, 0) else None),
        "vote_source": "catalogue" if cv else "record",
        "vetoed_by": vetoed_by if ev["outcome"] == "vetoed" else [],
        "cluster": f"{meeting['symbol']}#c{ev['cluster'] + 1}",
        "cluster_size": ev["cluster_size"],
        "first_para": ev["first_para"],
        "last_para": ev["last_para"],
        "n_statements_before": sum(s["member"] for s in before),
        "n_statements_after": len(mem_after),
        "n_nonmember_statements": sum(not s["member"] for s in before + after),
        "n_president_national": sum(s["national"] for s in before + after),
        "before_announced": bool(before) and ev["before_announced"],
        "n_sentences_after": sum(n_sentences(s["text"], s["speaker"]) for s in mem_after),
        "speakers_before": [s["affiliation"] for s in before],
        "speakers_after": [s["affiliation"] for s in after],
        "parse_flags": flags,
    }
    return row, [{"event_id": event_id, **v} for v in vote_rows]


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
    meeting: dict, record: dict, drafts: list[dict], votes: list[dict], speeches: list[dict], codes
) -> tuple[list[dict], list[dict], dict]:
    """Builds the vote events of one meeting.

    Args:
        meeting: The meeting row from meetings.jsonl.
        record: The result of record.read_record() for the meeting.
        drafts: Catalogue drafts and amendments linked to the meeting.
        votes: Catalogue voting records linked to the meeting.
        speeches: Speech-index entries of the meeting.
        codes: Country name to ISO3 (countries.CountryCodes).

    Returns:
        The vote_events rows, the event_votes rows and a QA summary of the meeting.
    """
    by_draft = {d["draft"]: d for d in drafts}
    # The voting data has its own draft link (993), which is sometimes wrong (resolution 2783 points
    # to S/2025/435, the ICJ draft). The resolution is safer: draft record -> resolution.
    draft_of = {d["resolution"]: d["draft"] for d in drafts if d["resolution"]}
    by_vote = {draft_of.get(v["resolution"], v["draft"]): v for v in votes}

    events, vote_rows = [], []
    for seq, ev in enumerate(record["events"], 1):
        row, rows = merge_event(
            {**ev, "seq": seq}, meeting, record["members"], by_draft, by_vote, codes
        )
        events.append(row)
        vote_rows += rows
    found = {e["draft"] for e in events}
    not_in_record, not_in_index = speech_index_diff(record, speeches)
    qa = {
        "symbol": meeting["symbol"],
        "year": meeting["year"],
        "record_type": meeting.get("record_type", "verbatim"),
        "n_events": len(record["events"]),
        "n_unattached": len(record["unattached"]),
        "catalogue_only_drafts": sorted(set(by_draft) - found, key=natural_key),
        "catalogue_only_votes": sorted({v or "?" for v in by_vote} - found, key=natural_key),
        "index_not_in_record": sorted(not_in_record),
        "record_not_in_index": sorted(not_in_index),
        "n_indexed": len(speeches),
        "near_misses": record["near_misses"],
    }
    return events, vote_rows, qa


def main() -> None:
    """Writes vote_events.jsonl, event_votes.jsonl and count_report.md."""
    meetings = {m["symbol"]: m for m in read_jsonl(MEETINGS)}
    cat_votes = read_jsonl(CATALOG_VOTES)
    drafts_at = by(read_jsonl(CATALOG_DRAFTS), lambda d: d["meetings"])
    votes_at = by(cat_votes, lambda v: [v["meeting"]])
    speeches_at = by(read_jsonl(CATALOG_SPEECHES), lambda s: [s["meeting"]])
    codes = CountryCodes(cat_votes)

    events, votes, per_meeting = [], [], []
    for meeting, record in load_records():
        sym = meeting["symbol"]
        ev_rows, vote_rows, qa = count_meeting(
            meeting, record, drafts_at[sym], votes_at[sym], speeches_at[sym], codes
        )
        events += ev_rows
        votes += vote_rows
        per_meeting.append(qa)

    write_jsonl(VOTE_EVENTS, events)
    write_jsonl(EVENT_VOTES, votes)
    COUNT_REPORT.write_text(report(meetings, per_meeting, events, codes.unmapped), encoding="utf-8")
    print(f"{len(events)} vote events, {len(votes)} country votes from {len(per_meeting)} records")
    print(f"-> {VOTE_EVENTS}\n-> {EVENT_VOTES}\n-> {COUNT_REPORT}")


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


def report(meetings: dict, per_meeting: list[dict], ev: list[dict], unmapped: set[str]) -> str:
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
        f"Generated {date.today().isoformat()} by `notebooks/Simon/sc/ingest/count.py`. Counts cover "
        "**only the records fetched so far** (first table), not yet the whole of years 80–81. "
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
        "Communiqué": count(lambda r: r.get("record_type") == "communiqué"),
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
        f"({sum(p['n_indexed'] == 0 and p['record_type'] == 'verbatim' for p in per_meeting)} "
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
    if unmapped:
        out += ["", f"Names with no ISO3 code (ms_code empty): {', '.join(sorted(unmapped))}"]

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
