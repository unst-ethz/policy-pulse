"""Writes the frozen sentence table the reason model is labelled and trained on.

Labels point to sentence IDs, so the sentences must never change once labelling starts. This script
writes a VERSIONED copy (`sc_reason_sentences`, field `version`) and never overwrites it. A re-run
checks the frozen copy: its rows must still give the SHA-256 of its manifest (`sc_reason_versions`),
and for every frozen sentence, `sentences[k].text` and `para` of its statement must be equal, and so
must the statement's `text_sha256`. Else it stops and says what differs. To change the sentences,
write a new version (`--version 2`) and keep the old labels with the old one. The splitting rules
are in sc/splitter.py. `load_statements()` is how the labelling and training code reads a table.

Scope: statements of Council members linked to a vote on a DRAFT resolution
(`derived.links` to a vote event with `event_type = draft`, `speaker.affiliation` in
`meetings.members`), before and after the vote, group statements included (flag `collective`). A
statement linked to several drafts appears once, with all its drafts. The vote is NOT stored here,
because the model never sees it.

The rows keep the field names of version 1, which the labelling and training code reads. Version 1
also has `start`/`end` (offsets into the old statement text); later versions do not, because the
statements no longer store the text in one piece.

Splits, by meeting and time:
- `train`: 2025 meetings before 1 Nov 2025 (the teacher labels these).
- `dev`: 2025 meetings from 1 Nov 2025 (the teacher labels these).
- `test`: all 2026 meetings (held out from the teacher).
- Other years: the build stops. Give a new year its split in `split_of` first.

    uv run python -m sc.reason.sentences                 # checks version 1
    uv run python -m sc.reason.sentences --version 2     # a new frozen version

Run from notebooks/Simon.
Output: `sc_reason_sentences` (one row per sentence, `sentence_id` = `<statement_id>:<k>`),
`sc_reason_versions` (the manifest: hash, counts, rules), and
DATA_DIR/reason/sentences_v<N>.sample.md (a few statements to read by eye).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict

from sc.common import DATA_DIR, council_year, now
from sc.db import MEETINGS, REASON_SENTENCES, REASON_VERSIONS, STATEMENTS, VOTE_EVENTS, db, save
from sc.splitter import ABBREVIATIONS, SPLITTER_VERSION

VERSION = 1  # the frozen table that the labels point to
REASON_DIR = DATA_DIR / "reason"  # files: Label Studio, agent runs, model weights, samples
DEV_FROM = "2025-11-01"  # first day of dev; train is 2025 before it
TEST_YEAR = 81  # Council year 81 = 2026
TRAIN_DEV_YEAR = 80  # Council year 80 = 2025: train before DEV_FROM, dev from it


def table_rows(version: int = VERSION) -> list[dict]:
    """Returns the rows of a frozen table in table order; exits if the version does not exist."""
    rows = list(db()[REASON_SENTENCES].find({"version": version}, {"_id": 0, "version": 0}))
    if not rows:
        sys.exit(f"{REASON_SENTENCES}: no version {version}")
    rows.sort(key=lambda r: (r["date"], r["meeting"], r["statement_id"], r["k"]))
    return rows


def load_statements(version: int = VERSION) -> dict[str, list[dict]]:
    """Returns a frozen table as statement ID -> sentence rows ordered by `k`."""
    out: dict[str, list[dict]] = {}
    for r in table_rows(version):
        out.setdefault(r["statement_id"], []).append(r)
    for rows in out.values():
        rows.sort(key=lambda r: r["k"])
    return out


def table_sha256(rows: list[dict]) -> str:
    """Returns the SHA-256 of a table as JSON Lines (version 1 was frozen as such a file)."""
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_of(date: str, year: int) -> str:
    """Returns "train", "dev" or "test" for a meeting date and Council year.

    Raises:
        ValueError: A year without a split. Else a new year (2027) would silently go into dev,
            which selects the best epoch and which the SC page shows as Nov-Dec 2025.
    """
    if year == TEST_YEAR:
        return "test"
    if year == TRAIN_DEV_YEAR:
        return "train" if date < DEV_FROM else "dev"
    raise ValueError(f"no split for Council year {year} (meeting of {date}): set it in split_of")


def build() -> tuple[list[dict], dict]:
    """Builds the sentence rows of a new version (sorted) and a count of problems found."""
    events = {e["_id"]: e for e in db()[VOTE_EVENTS].find()}
    members = {m["_id"]: set(m.get("members", [])) for m in db()[MEETINGS].find({}, ["members"])}
    rows, problems = [], Counter()
    for s in db()[STATEMENTS].find({"source_dataset": "SC", "derived.links": {"$exists": True}}):
        sp = s["speaker"]
        ls = [lk for lk in s.get("derived", {}).get("links", [])
              if events[lk["vote_event_id"]]["event_type"] == "draft"]  # fmt: skip
        if not ls or sp["affiliation"] not in members[s["meeting"]]:
            continue
        types = sorted({lk["timing"].removesuffix("_vote") for lk in ls})
        if len(types) > 1:
            problems["statement both before and after"] += 1
        if not sp["label"]:
            problems["no speaker label"] += 1
        year, date = council_year(s["date"]), s["date"].date().isoformat()
        meta = {
            "statement_id": s["_id"],
            "meeting": s["meeting"],
            "date": date,
            "year": year,
            "split": split_of(date, year),
            "role": sp["role"],
            "affiliation": sp["affiliation_as_printed"],
            "ms_code": sp["affiliation"],
            "spoke_in": sp["spoke_in"],
            "collective": sp["on_behalf_of"] is not None,
            "on_behalf": sp["on_behalf_of"],
            "statement_type": types[0],
            "link_scope": sorted({lk["scope"] for lk in ls}),
            "drafts": sorted({lk["symbol"] for lk in ls if lk["symbol"]}),
            "event_ids": sorted({lk["vote_event_id"] for lk in ls}),
            "provisional": s["provisional"],
            "text_sha256": s["text_sha256"],
            "record_sha256": s["record_sha256"],
        }
        n = len(s["sentences"])
        for k, sent in enumerate(s["sentences"]):
            rows.append({
                "sentence_id": f"{s['_id']}:{k}", "k": k, "n_in_statement": n, "para": sent["para"],
                "text": sent["text"], "n_words": len(sent["text"].split()), **meta,
            })  # fmt: skip
    rows.sort(key=lambda r: (r["date"], r["meeting"], r["statement_id"], r["k"]))
    return rows, dict(problems)


def check_frozen(version: int) -> Counter:
    """Checks a frozen table: its manifest hash, and that each frozen sentence still equals
    `sentences[k].text` and `para` of its statement, with the same `text_sha256`.

    Returns:
        The number of frozen sentences per problem; empty if all match.
    """
    rows = table_rows(version)
    problems = Counter()
    if table_sha256(rows) != db()[REASON_VERSIONS].find_one({"_id": version})["sha256"]:
        problems["table differs from its manifest hash"] += 1
    frozen = defaultdict(list)
    for r in rows:
        frozen[r["statement_id"]].append(r)
    fields = ["text_sha256", "sentences.text", "sentences.para"]
    seen = set()
    for s in db()[STATEMENTS].find({"_id": {"$in": list(frozen)}}, fields):
        seen.add(s["_id"])
        rows = frozen[s["_id"]]
        for r in rows:
            if r["text_sha256"] != s["text_sha256"]:
                problems["statement text changed"] += 1
            elif r["k"] >= len(s["sentences"]):
                problems["sentence missing"] += 1
            elif s["sentences"][r["k"]]["text"] != r["text"]:
                problems["sentence text differs"] += 1
            elif s["sentences"][r["k"]]["para"] != r["para"]:
                problems["paragraph differs"] += 1
        if len(s["sentences"]) != rows[0]["n_in_statement"]:
            problems["number of sentences differs"] += 1
    problems["statement missing"] += sum(len(v) for k, v in frozen.items() if k not in seen)
    return +problems


def checks(rows: list[dict]) -> dict:
    """Returns signs of a wrong split, for the manifest and the sample file."""
    ends_abbrev = [r["sentence_id"] for r in rows
                   if re.search(r"\b(?:Mr|Mrs|Ms|Dr|No|Art)\.$", r["text"])]  # fmt: skip
    starts_lower = [r["sentence_id"] for r in rows if r["text"][:1].islower()]
    very_long = [r["sentence_id"] for r in rows if r["n_words"] > 100]
    short = Counter(r["text"] for r in rows if r["n_words"] < 3)
    return {
        "ends_with_abbreviation": ends_abbrev,
        "starts_lowercase": starts_lower[:50],
        "n_starts_lowercase": len(starts_lower),
        "over_100_words": very_long,
        "under_3_words": dict(short.most_common(25)),
        "n_under_3_words": sum(short.values()),
    }


def counts(rows: list[dict]) -> dict:
    """Returns meeting, statement and sentence counts per split."""
    out = {}
    for split in ("train", "dev", "test"):
        rs = [r for r in rows if r["split"] == split]
        out[split] = {
            "meetings": len({r["meeting"] for r in rs}),
            "statements": len({r["statement_id"] for r in rs}),
            "sentences": len(rs),
            "before_vote_statements": len(
                {r["statement_id"] for r in rs if r["statement_type"] == "before"}
            ),
            "group_statements": len({r["statement_id"] for r in rs if r["collective"]}),
        }
    return out


def sample_md(rows: list[dict], chk: dict, n: int = 3) -> str:
    """Returns Markdown with a few split statements per split, for a read by eye."""
    rng = random.Random(0)
    by_st = defaultdict(list)
    for r in rows:
        by_st[r["statement_id"]].append(r)
    lines = ["# Sentence sample (read to check the splitter)", ""]
    for split in ("train", "dev", "test"):
        ids = sorted({r["statement_id"] for r in rows if r["split"] == split})
        for sid in rng.sample(ids, min(n, len(ids))):
            rs = by_st[sid]
            lines += [
                f"## {sid} ({rs[0]['affiliation']}, {split}, {rs[0]['statement_type']} the vote)",
                "",
            ]
            lines += [f"{r['k']:>3}. {r['text']}" for r in rs] + [""]
    lines += ["## Checks", "", "```", json.dumps(chk, indent=1, ensure_ascii=False), "```", ""]
    return "\n".join(lines)


def main() -> None:
    """Writes a new frozen table, or checks an existing one."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version", type=int, default=VERSION)
    args = ap.parse_args()

    if db()[REASON_VERSIONS].find_one({"_id": args.version}):
        problems = check_frozen(args.version)
        if not problems:
            print(f"sentences v{args.version} is frozen and still matches the statements.")
            return
        print(f"STOP: sentences v{args.version} is frozen and differs: {dict(problems)}\n"
              f"  Labels point to the frozen ids. Find the cause (changed statements or "
              f"splitter), then write a new version with --version {args.version + 1}.",
              file=sys.stderr)  # fmt: skip
        sys.exit(1)

    rows, problems = build()
    digest = table_sha256(rows)
    docs = [{"_id": f"v{args.version}/{r['sentence_id']}", "version": args.version, **r}
            for r in rows]  # fmt: skip
    save(REASON_SENTENCES, docs)
    chk = checks(rows)
    manifest = {
        "_id": args.version,
        "created_at": now(),
        "sha256": digest,
        "n_sentences": len(rows),
        "splitter_version": SPLITTER_VERSION,
        "rules": {
            "scope": "member statements linked to a draft vote",
            "dev_from": DEV_FROM,
            "test_year": TEST_YEAR,
            "train_dev_year": TRAIN_DEV_YEAR,
            "abbreviations": sorted(ABBREVIATIONS),
        },  # fmt: skip
        "counts": counts(rows),
        "problems": problems,
        "checks": {k: (v if not isinstance(v, list) else v[:50]) for k, v in chk.items()},
    }
    db()[REASON_VERSIONS].insert_one(manifest)
    REASON_DIR.mkdir(parents=True, exist_ok=True)
    (REASON_DIR / f"sentences_v{args.version}.sample.md").write_text(sample_md(rows, chk))
    print(f"wrote sentences v{args.version} ({len(rows)} sentences, sha256 {digest[:12]}…)")
    print(json.dumps(manifest["counts"], indent=1))
    print("problems:", problems)


if __name__ == "__main__":
    main()
