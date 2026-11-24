"""Step 6, preparation: the frozen sentence table the reason model is labelled and trained on.

The reason model labels whole sentences (plan, choice 7). Labels point to sentence ids, so the
sentences must never change once labelling starts: a changed splitter would move every label. This
script therefore writes a VERSIONED copy and never overwrites it. A re-run either confirms that the
frozen copy is still what the current code and data produce, or stops and says what differs; to
change the sentences, write a new version (`--version 2`) and keep the old labels with the old one.

Scope (plan, choice 1): statements of Council members linked to a vote on a DRAFT resolution
(`statement_links.jsonl`, `event_type = draft`, `member = true`), before and after the vote,
group statements included (flag `collective`). One statement linked to several drafts in a cluster
appears once, with all its drafts. The vote is NOT stored here (choice 7: the model never sees it).

Splitting, per statement:
1. Remove the speaker prefix ("Mr. Nebenzia (Russian Federation) (spoke in Russian): "): the printed
   speaker name, its bracket groups and ":" (or "." / nothing, two PDF quirks). National statements
   of the President have no prefix and keep their whole text.
2. Paragraphs (blank line in `text`) are limits, except where the PDF broke a sentence at a page
   break: a paragraph without closing punctuation, or followed by one starting in lower case, is
   joined to the next ("…Plan of Action\\n\\n(JCPOA)."). Such sentences keep the "\\n\\n" in `text`
   (offsets stay exact); replace it by a space for display.
3. A sentence ends at . ! ? (plus closing quotes or brackets) followed by space and a capital,
   an opening quote or bracket. Not after an abbreviation ("Mr. President", "No. 5", "U.S.") or a
   single initial ("John F. Kennedy").
4. Every fragment is kept, even "Thank you." (`n_words` lets a reader filter).

This is the ONE splitter of the SC scripts: `count.py` (`n_sentences_after`) and `positions.py`
(cue sentences) call `sentence_texts()`. Changing the rules above therefore changes their outputs
too, and the frozen table check below will stop until a new version is written.

History: the sentence-count mismatch (Nov 2026). Before this script, `count.py` and `positions.py`
split with a simple regex (". " + capital). The plan's "about 3,900 sentences" for 2026 came from
it, and the first frozen table gave 4,065. Measured on v1:

| | 2025 | 2026 |
|---|---|---|
| old `count.py`: after-vote member statements, fragments of ≥3 words, old regex | 5,334 | 3,894 |
| this table, the same after-vote statements (= `count.py` now) | 5,308 | 3,881 |
| this table, plus before-vote statements | +469 | +184 |
| **this table, total** | **5,777** | **4,065** |

1. Scope (most of the gap): `count.py` counts the pool after the vote; this table also has the
   before-vote statements (choice 7 and the open question on them; 32 statements in all).
2. Splitter (net -13 in 2026, -26 in 2025 on the same statements). The old regex split after
   every ". " + capital: after "Mr."/"Ms."/"Mrs." (248 places in the 2026 after-vote text alone,
   mostly the speaker prefix and "Mr. President"), so one sentence became two; it then dropped
   fragments under 3 words, which hid the prefix pieces but not a "Mr. President, …" sentence cut
   in two. This splitter doesn't split there, joins sentences broken by a page break, drops the
   prefix, and keeps every fragment ("We tried.").
Fixed the same day: both scripts now use this splitter. Effect (compared run by run): links
byte-identical; stated positions and consistency unchanged (311 consistent, 5 ambiguous, 0
differ); 141 cue sentences lost only their leftover speaker prefix ("Yusuf (Somalia): As a
nation …" → "As a nation …"); `n_sentences_after` 5,334 → 5,308 (2025) and 3,894 → 3,881 (2026).

Offsets `start`/`end` index into the statement's `text` (whose hash is `text_sha256`), so
`text[start:end] == sentence`; the record version is `record_sha256`.

Splits, by meeting and time (plan, choice 12), for the prototype:
- `train`: 2025 meetings before 1 Nov 2025 (the teacher labels these)
- `dev`: 2025 meetings from 1 Nov 2025 (teacher labels; model choice, rough threshold)
- `test`: all 2026 meetings (held out from the teacher; the human evaluation set is drawn from here)

    uv run python sentences.py                 # writes or checks reason/sentences_v1.*
    uv run python sentences.py --version 2     # a new frozen version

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

from common import DATA_DIR, STATEMENT_LINKS, STATEMENTS, iter_jsonl, read_jsonl

REASON_DIR = DATA_DIR / "reason"
SPLITTER_VERSION = "1"
DEV_FROM = "2025-11-01"  # first day of dev; train is 2025 before it
TEST_YEAR = 81  # Council year 81 = 2026

# Candidate sentence end: . ! ? (repeated), closing quotes/brackets, then space + (opening quote or
# bracket) + capital. The check for abbreviations is done in code (variable-width look-behind).
END = re.compile(r"[.!?]+[”\"’)\]]*(?=\s+[“\"‘(\[]?[A-Z])")
# Lower-case words before "." that do not end a sentence when a capital follows.
ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "st", "no", "nos", "art", "arts", "para", "paras", "p", "pp",
    "vol", "ch", "sect", "e.g", "i.e", "vs", "jr", "sr", "gen", "lt", "col", "amb", "h.e", "u.s",
    "u.k", "u.n", "fig", "op", "cf", "approx", "v",
}  # fmt: skip
# A paragraph that ends like this closes a sentence; otherwise the PDF broke it (page break).
PARA_END = re.compile(r"[.!?…:;][”\"’)\]]*$")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def body_start(text: str, speaker: str | None) -> int:
    """Offset after the speaker prefix, or 0 if the text doesn't start with the speaker's name."""
    if not speaker or not text.startswith(speaker):
        return 0
    # Name, then bracket groups ("(Greece)", "(spoke in French)"), then usually ":" (once missing,
    # once "." instead: "Mr. Brown II (Liberia). I have the honour", S/PV.10241).
    m = re.compile(re.escape(speaker) + r"(?:\s*\([^)\n]*\))*\s*[:.]?\s+").match(text)
    return m.end() if m else 0


def is_abbreviation(text: str, dot: int) -> bool:
    """True if the "." at `dot` closes an abbreviation or an initial, not a sentence."""
    word = text[:dot].rsplit(None, 1)[-1] if text[:dot].strip() else ""
    word = word.lstrip('(“"‘[')
    return word.lower() in ABBREVIATIONS or bool(re.fullmatch(r"[A-Z]", word))


def paragraph_units(text: str, start: int) -> list[tuple[int, int, int]]:
    """(first paragraph index, start, end) of text blocks; a paragraph the PDF broke mid-sentence
    (no closing punctuation, or the next one starts in lower case) is joined to the next."""
    blocks, a = [], start
    for sep in [*re.finditer(r"\n\s*\n", text[start:]), None]:
        b = start + sep.start() if sep else len(text)
        seg = text[a:b]
        if seg.strip():  # trim to the text itself
            blocks.append((a + len(seg) - len(seg.lstrip()), b - (len(seg) - len(seg.rstrip()))))
        if sep:
            a = start + sep.end()
    units: list[list[int]] = []
    for i, (a, b) in enumerate(blocks):
        if units:
            prev = text[units[-1][1] : units[-1][2]]
            broken = not PARA_END.search(prev) or (
                prev.endswith(".") and is_abbreviation(prev, len(prev) - 1)
            )
            if broken or text[a : a + 1].islower():
                units[-1][2] = b
                continue
        units.append([i, a, b])
    return [tuple(u) for u in units]


def split_sentences(text: str, start: int = 0) -> list[tuple[int, int, int]]:
    """(paragraph index, start, end) of each sentence in text[start:], offsets into `text`. The
    paragraph index is that of the paragraph the sentence starts in (after joining broken ones)."""
    out = []
    for para, (_, a, b) in enumerate(paragraph_units(text, start)):
        block, cut = text[a:b], 0
        for m in END.finditer(block):
            if m.group() == "." and is_abbreviation(block, m.start()):
                continue
            out.append((para, a + cut, a + m.end()))
            cut = m.end()
        out.append((para, a + cut, b))
    # Trim whitespace inside each span; drop empty ones.
    trimmed = []
    for p, a, b in out:
        seg = text[a:b]
        a2 = a + len(seg) - len(seg.lstrip())
        b2 = b - (len(seg) - len(seg.rstrip()))
        if b2 > a2:
            trimmed.append((p, a2, b2))
    return trimmed


def sentence_texts(text: str, speaker: str | None = None) -> list[str]:
    """The sentences of a statement as plain strings (prefix removed when `speaker` is given,
    page-break joins flattened to a space). The one splitter of the SC scripts: count.py and
    positions.py use it too."""
    return [
        re.sub(r"\s*\n\s*", " ", text[a:b])
        for _, a, b in split_sentences(text, body_start(text, speaker))
    ]


def split_of(date: str, year: int) -> str:
    if year == TEST_YEAR:
        return "test"
    return "train" if date < DEV_FROM else "dev"


def build() -> tuple[list[dict], dict]:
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
    """Signs of a wrong split, for the manifest and the sample file."""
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
    """A few whole statements, split, for a quick read by eye."""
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
