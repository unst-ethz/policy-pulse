"""Step 6: write the frozen sentence table the reason model is labelled and trained on.

Labels point to sentence IDs, so the sentences must never change once labelling starts. This script
writes a VERSIONED copy and never overwrites it. A re-run either confirms that the frozen copy
still matches the current code and data, or stops and says it differs. To change the sentences,
write a new version (`--version 2`) and keep the old labels with the old one. The splitting rules
are in sc/splitter.py.

Scope: statements of Council members linked to a vote on a DRAFT resolution
(`statement_links.jsonl`, `event_type = draft`, `member = true`), before and after the vote, group
statements included (flag `collective`). A statement linked to several drafts appears once, with
all its drafts. The vote is NOT stored here, because the model never sees it.

Offsets `start`/`end` index into the statement's `text` (hash `text_sha256`), so
`text[start:end] == sentence`. The record version is `record_sha256`.

Splits, by meeting and time:
- `train`: 2025 meetings before 1 Nov 2025 (the teacher labels these).
- `dev`: 2025 meetings from 1 Nov 2025 (the teacher labels these).
- `test`: all 2026 meetings (held out from the teacher).

    uv run python -m sc.reason.sentences                 # writes or checks reason/sentences_v1.*
    uv run python -m sc.reason.sentences --version 2     # a new frozen version

Run from notebooks/Simon. Background and counts: REASON_STATUS.md.
Output in DATA_DIR/reason/: sentences_v<N>.jsonl (key `sentence_id` = `<statement_id>:<k>`),
sentences_v<N>.manifest.json (input and output hashes, counts, rules), sentences_v<N>.sample.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

from sc.common import (
    DATA_DIR,
    STATEMENT_LINKS,
    STATEMENTS,
    iter_jsonl,
    read_jsonl,
    sha256_file,
)
from sc.splitter import ABBREVIATIONS, SPLITTER_VERSION, body_start, split_sentences

REASON_DIR = DATA_DIR / "reason"
DEV_FROM = "2025-11-01"  # first day of dev; train is 2025 before it
TEST_YEAR = 81  # Council year 81 = 2026

def split_of(date: str, year: int) -> str:
    """Returns "train", "dev" or "test" for a meeting date and Council year."""
    if year == TEST_YEAR:
        return "test"
    return "train" if date < DEV_FROM else "dev"


def build() -> tuple[list[dict], dict]:
    """Builds the sentence rows (sorted) and a count of problems found."""
    links = [x for x in read_jsonl(STATEMENT_LINKS) if x["event_type"] == "draft" and x["member"]]
    by_statement: dict[str, list[dict]] = defaultdict(list)
    for x in links:
        by_statement[x["statement_id"]].append(x)

    rows, problems = [], Counter()
    for s in iter_jsonl(STATEMENTS):
        sid = s["statement_id"]
        if sid not in by_statement:
            continue
        ls = by_statement[sid]
        types = sorted({x["statement_type"] for x in ls})
        if len(types) > 1:
            problems["statement both before and after"] += 1
        text = s["text"]
        b = body_start(text, s["speaker"])
        if b == 0:
            problems["no speaker prefix (kept whole text)"] += 1
        meta = {
            "statement_id": sid,
            "meeting": s["symbol"],
            "date": s["date"],
            "year": s["year"],
            "split": split_of(s["date"], s["year"]),
            "role": s["role"],
            "affiliation": s["affiliation"],
            "ms_code": ls[0]["ms_code"],
            "spoke_in": s["spoke_in"],
            "collective": s["collective"],
            "on_behalf": s["on_behalf"],
            "statement_type": types[0],
            "link_scope": sorted({x["link_scope"] for x in ls}),
            "drafts": sorted({x["draft"] for x in ls if x["draft"]}),
            "event_ids": sorted({x["event_id"] for x in ls}),
            "provisional": s["provisional"],
            "text_sha256": s["text_sha256"],
            "record_sha256": s["record_sha256"],
        }
        spans = split_sentences(text, b)
        for k, (para, a, z) in enumerate(spans):
            sent = text[a:z]
            assert text[a:z] == sent and sent.strip() == sent
            rows.append({
                "sentence_id": f"{sid}:{k}", "k": k, "n_in_statement": len(spans), "para": para,
                "start": a, "end": z, "text": sent, "n_words": len(sent.split()), **meta,
            })  # fmt: skip
    rows.sort(key=lambda r: (r["date"], r["meeting"], r["statement_id"], r["k"]))
    return rows, dict(problems)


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
    """Writes the frozen table, or checks it against the current code and data."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()

    REASON_DIR.mkdir(parents=True, exist_ok=True)
    out = REASON_DIR / f"sentences_v{args.version}.jsonl"
    manifest_path = REASON_DIR / f"sentences_v{args.version}.manifest.json"
    sample_path = REASON_DIR / f"sentences_v{args.version}.sample.md"

    rows, problems = build()
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    digest = hashlib.sha256(payload).hexdigest()

    if out.exists():
        frozen = sha256_file(out)
        if frozen == digest:
            print(f"{out.name} is frozen and still matches the current code and data "
                  f"({len(rows)} sentences).")  # fmt: skip
            return
        print(f"STOP: {out.name} is frozen and differs from what the code produces now.\n"
              f"  frozen {frozen[:12]}…, now {digest[:12]}…\n"
              f"  Labels point to the frozen ids. Find the cause (changed statements or "
              f"splitter), then write a new version with --version {args.version + 1}.",
              file=sys.stderr)  # fmt: skip
        sys.exit(1)

    out.write_bytes(payload)
    chk = checks(rows)
    manifest = {
        "version": args.version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": digest,
        "n_sentences": len(rows),
        "splitter_version": SPLITTER_VERSION,
        "rules": {
            "scope": "member statements linked to a draft vote",
            "dev_from": DEV_FROM,
            "test_year": TEST_YEAR,
            "abbreviations": sorted(ABBREVIATIONS),
        },  # fmt: skip
        "inputs": {p.name: sha256_file(p) for p in (STATEMENTS, STATEMENT_LINKS)},
        "counts": counts(rows),
        "problems": problems,
        "checks": {k: (v if not isinstance(v, list) else v[:50]) for k, v in chk.items()},
    }
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    sample_path.write_text(sample_md(rows, chk))
    print(f"wrote {out} ({len(rows)} sentences, sha256 {digest[:12]}…)")
    print(json.dumps(manifest["counts"], indent=1))
    print("problems:", problems)


if __name__ == "__main__":
    main()
