"""Step 4: country names as printed in the records -> ISO3 (the app's country codes).

The plan asks for a closed, fully reviewed table (vote_rationale_decisions.md, "Linking" 6). This
script proposes it; a person reviews it. Every distinct name from the statements (speaker
headings, the President's national statements) and the roll calls goes into
`country_names.csv`, mapped in this order:

1. rows already marked `reviewed = yes` in the CSV (kept as they are on every re-run)
2. MANUAL below: observers and organisations that member_states doesn't have
3. member_states (the app's table: English names, former names, variants), exact match only
4. the catalogue's voting data (Council members), by longest prefix ("United Kingdom" ⊂ "United
   Kingdom of Great Britain and Northern Ireland")

Unmapped names keep an empty `ms_code`; links.py and positions.py leave them out and say so.
The module also holds the name helpers count.py, links.py and positions.py share.

    uv run python countries.py      # after statements.py (and count.py for the roll calls)
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter

from common import (
    CATALOG_VOTES,
    COUNTRY_NAMES,
    EVENT_VOTES,
    REPO_ROOT,
    STATEMENTS,
    read_jsonl,
)

# Not in member_states: observer States and organisations that speak in the Council.
MANUAL = {
    "state of palestine": ("PSE", "observer"),
    "palestine": ("PSE", "observer"),
    "holy see": ("VAT", "observer"),
    "european union": (None, "organisation"),
    "african union": (None, "organisation"),
    "league of arab states": (None, "organisation"),
    "organisation of islamic cooperation": (None, "organisation"),
}
FIELDS = ["name", "ms_code", "kind", "method", "reviewed", "n_uses", "example"]


# --------------------------------------------------------------------------- name helpers


def country_key(name: str) -> str:
    """Comparable form of a country/affiliation: 'Iran (Islamic Republic of)' and 'Islamic Republic
    of Iran' -> 'islamic republic of iran'; 'Pakistan. Deputy Prime Minister' -> 'pakistan';
    'the Republic of Korea' -> 'republic of korea'."""
    name = re.sub(r"^the\s+", "", name.replace("’", "'").split(". ")[0].strip(), flags=re.I)
    m = re.fullmatch(r"(.+?) \((.+)\)", name)
    return (f"{m.group(2)} {m.group(1)}" if m else name).lower()


def same_country(a: str, b: str) -> bool:
    """Equal, or one is the other plus a prefix/suffix: 'Bolivia' ~ 'Plurinational State of …'."""
    a, b = country_key(a), country_key(b)
    return a == b or any(x.startswith(y + " ") or x.endswith(" " + y) for x, y in ((a, b), (b, a)))


def prefix_match(short: str, full: str) -> bool:
    """'United Kingdom' matches 'United Kingdom of Great Britain and Northern Ireland'."""
    return full.lower() == short.lower() or full.lower().startswith(short.lower() + " ")


class CountryCodes:
    """Printed name -> ISO3 from the catalogue's voting data (upper-case short names such as
    'UNITED KINGDOM'), matched to the record's full names by longest prefix."""

    def __init__(self, catalog_votes: list[dict]):
        self.names = {v["ms_name"].lower(): v["ms_code"] for r in catalog_votes for v in r["votes"]}
        self.permanent = {v["ms_code"] for r in catalog_votes for v in r["votes"] if v["permanent"]}
        self.unmapped: set[str] = set()

    def __call__(self, name: str) -> str | None:
        hits = [n for n in self.names if prefix_match(n, name)]
        if not hits:
            self.unmapped.add(name)
            return None
        return self.names[max(hits, key=len)]


def load_table() -> dict[str, str | None]:
    """The reviewed/proposed table as {name as printed: ISO3 or None}, for links.py/positions.py."""
    if not COUNTRY_NAMES.exists():
        sys.exit(f"{COUNTRY_NAMES.name} missing: run countries.py first")
    with COUNTRY_NAMES.open(encoding="utf-8") as f:
        return {r["name"]: r["ms_code"] or None for r in csv.DictReader(f)}


# --------------------------------------------------------------------------- step 4


def member_states() -> dict[str, str]:
    """country_key -> ISO3 from the app's member_states table (all name variants), or {}."""
    try:
        sys.path.insert(0, str(REPO_ROOT))
        from app.un_data_stream.data import db  # noqa: PLC0415

        db.load_env()
        with db.create_engine().connect() as conn:
            ms = db.read_table(conn, "member_states", ["iso_code", "name_en", "other_names"])
    except Exception as e:  # no DB / no .env: the catalogue still covers Council members
        print(f"member_states not available ({type(e).__name__}); Council members only")
        return {}
    keys = {}
    for r in ms.itertuples():
        for n in [r.name_en, *(r.other_names or "").split(";")]:
            if n.strip():
                keys.setdefault(country_key(n), r.iso_code)
    return keys


def names_in_records() -> tuple[Counter, dict[str, str]]:
    """Every name as printed, with how often it occurs and one meeting it occurs in."""
    uses, example = Counter(), {}
    rows = [(s["affiliation"], s["symbol"]) for s in read_jsonl(STATEMENTS) if s["affiliation"]]
    rows += [(v["ms_name"], v["event_id"].split("#")[0])
             for v in read_jsonl(EVENT_VOTES) if v["source"] == "record"]  # fmt: skip
    for name, where in rows:
        uses[name] += 1
        example.setdefault(name, where)
    return uses, example


def main() -> None:
    uses, example = names_in_records()
    reviewed = {}
    if COUNTRY_NAMES.exists():
        with COUNTRY_NAMES.open(encoding="utf-8") as f:
            reviewed = {r["name"]: r for r in csv.DictReader(f)
                        if r["reviewed"].strip().lower() in ("yes", "y", "true", "1")}  # fmt: skip
    ms_keys, catalogue = member_states(), CountryCodes(read_jsonl(CATALOG_VOTES))

    rows = []
    for name in sorted(uses):
        key = country_key(name)
        if name in reviewed:
            r = reviewed[name]
            code, kind, method = r["ms_code"] or None, r["kind"], "reviewed"
        elif key in MANUAL:
            (code, kind), method = MANUAL[key], "manual"
        elif key in ms_keys:
            code, kind, method = ms_keys[key], "state", "member_states"
        elif code := catalogue(name):
            kind, method = "state", "catalogue"
        else:
            code, kind, method = None, "unknown", "unmapped"
        rows.append({"name": name, "ms_code": code or "", "kind": kind, "method": method,
                     "reviewed": "yes" if name in reviewed else "no",
                     "n_uses": uses[name], "example": example[name]})  # fmt: skip

    with COUNTRY_NAMES.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    by_method = Counter(r["method"] for r in rows)
    print(f"{len(rows)} names: " + ", ".join(f"{n} {m}" for m, n in by_method.most_common()))
    unmapped = [r["name"] for r in rows if r["method"] == "unmapped"]
    if unmapped:
        print(f"unmapped (left out of links/positions until reviewed): {unmapped}")
    print(f"-> {COUNTRY_NAMES}  (review: set ms_code/kind, then reviewed = yes)")


if __name__ == "__main__":
    main()
