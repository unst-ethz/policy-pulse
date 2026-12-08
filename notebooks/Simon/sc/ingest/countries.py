"""Maps country names as printed in the records to ISO3 codes, for review by a person.

Every distinct name from the parsed records (speaker headings, national statements, cover pages,
roll calls) goes into `sc_country_names` (`_id` = the name). The first source that knows it wins:

1. rows already marked `reviewed: true` (kept on every re-run, also when no record uses the name)
2. MANUAL: observers that member_states does not have
3. member_states (the app's table: English names, former names, variants), exact match
4. the catalogue's voting data (Council members), by longest prefix

`kind` uses the data-layer plan's sponsor types: `state`, `observer` (observer States and
organisations such as the European Union), `un_body`, `group`, `unknown`. Unmapped names keep
`iso_code: null`; statements.py then stores no `speaker.affiliation`, and positions.py leaves
them out.
To review a name, set `iso_code` and `kind` on its document and `reviewed: true` (Compass, mongosh).
The module also holds the name helpers that record.py, count.py and statements.py share.

    uv run python -m sc.ingest.countries      # after paragraphs.py and catalog.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter

from sc.common import REPO_ROOT
from sc.db import CATALOG_VOTES, COUNTRY_NAMES, db, job_done, save

# Not in member_states: observer States and organisations that speak in the Council.
MANUAL = {
    "state of palestine": ("PSE", "observer"),
    "palestine": ("PSE", "observer"),
    "holy see": ("VAT", "observer"),
    "european union": (None, "observer"),
    "african union": (None, "observer"),
    "league of arab states": (None, "observer"),
    "organisation of islamic cooperation": (None, "observer"),
    # Named only in the President's announcement ("the Permanent Observer of …"), record.py FLOOR.
    "sovereign order of malta": (None, "observer"),
    "international organisation of la francophonie": (None, "observer"),
    "intergovernmental authority on development": (None, "observer"),
    "international atomic energy agency": (None, "un_body"),
}
KINDS = ("state", "observer", "un_body", "group", "unknown")


def country_key(name: str) -> str:
    """Returns a comparable lower-case form of a country name.

    'Iran (Islamic Republic of)' and 'Islamic Republic of Iran' both give
    'islamic republic of iran'; 'Pakistan. Deputy Prime Minister' gives 'pakistan'.
    """
    name = re.sub(r"^the\s+", "", name.replace("’", "'").split(". ")[0].strip(), flags=re.I)
    m = re.fullmatch(r"(.+?) \((.+)\)", name)
    return (f"{m.group(2)} {m.group(1)}" if m else name).lower()


def same_country(a: str, b: str) -> bool:
    """Tells whether two names are equal or one adds a prefix or suffix to the other."""
    a, b = country_key(a), country_key(b)
    return a == b or any(x.startswith(y + " ") or x.endswith(" " + y) for x, y in ((a, b), (b, a)))


def prefix_match(short: str | None, full: str) -> bool:
    """Tells whether `full` is `short` or starts with it, as 'United Kingdom of Great Britain …'."""
    return bool(short) and (
        full.lower() == short.lower() or full.lower().startswith(short.lower() + " ")
    )


class CountryTable:
    """The reviewed name table: name as printed -> ISO3 and kind."""

    def __init__(self):
        self.rows = {r["_id"]: r for r in db()[COUNTRY_NAMES].find()}
        if not self.rows:
            sys.exit(f"{COUNTRY_NAMES} is empty: run countries.py first")

    def iso(self, name: str | None) -> str | None:
        """Returns the ISO3 code of a printed name, or None."""
        return self.rows.get(name, {}).get("iso_code")

    def kind(self, name: str | None) -> str:
        """Returns the kind of a printed name (`unknown` if the table lacks it)."""
        return self.rows.get(name, {}).get("kind", "unknown")


def catalogue_codes() -> dict[str, str]:
    """Returns {lower-case name: ISO3} from the catalogue's voting data ('united kingdom')."""
    return {v["ms_name"].lower(): v["ms_code"]
            for r in db()[CATALOG_VOTES].find({}, {"votes": 1}) for v in r["votes"]}  # fmt: skip


def by_prefix(name: str, codes: dict[str, str]) -> str | None:
    """Returns the ISO3 of the longest catalogue name that `name` starts with, or None.

    'United Kingdom of Great Britain and Northern Ireland' matches 'united kingdom'.
    """
    hits = [n for n in codes if prefix_match(n, name)]
    return codes[max(hits, key=len)] if hits else None


def member_states() -> dict[str, str]:
    """Returns {country_key: ISO3} from the app's member_states table, or {} without a database."""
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
    """Returns every printed name with its number of uses and one meeting where it occurs.

    Names: statement affiliations, Council members on the cover page, names in the roll calls.
    """
    from sc.ingest.record import load_records  # noqa: PLC0415 (record imports this module)

    uses, example = Counter(), {}
    for meeting, record in load_records():
        names = [s["affiliation"] for s in record["statements"] if s["affiliation"]]
        names += record["members"]
        names += [n for ev in record["events"] for ns in ev["lists"].values() for n in ns]
        for name in names:
            uses[name] += 1
            example.setdefault(name, meeting["_id"])
    return uses, example


def main() -> None:
    """Rebuilds sc_country_names, keeping the rows that a person has reviewed."""
    uses, example = names_in_records()
    stored = {r["_id"]: r for r in db()[COUNTRY_NAMES].find()}
    reviewed = {k: r for k, r in stored.items() if r.get("reviewed")}
    ms_keys, catalogue = member_states(), catalogue_codes()
    # Without the member_states table, keep its earlier matches; do not make them unmapped.
    ms_old = {} if ms_keys else {k: r for k, r in stored.items() if r["method"] == "member_states"}

    rows = []
    # A reviewed name stays even when no parsed record uses it any more (a corrected PDF): the
    # review is work that no job can make again.
    for name in sorted(set(uses) | set(reviewed)):
        key = country_key(name)
        if name in reviewed:
            r = reviewed[name]
            code, kind, method = r["iso_code"], r["kind"], "reviewed"
        elif key in MANUAL:
            (code, kind), method = MANUAL[key], "manual"
        elif key in ms_keys:
            code, kind, method = ms_keys[key], "state", "member_states"
        elif name in ms_old:
            code, kind, method = ms_old[name]["iso_code"], ms_old[name]["kind"], "member_states"
        elif code := by_prefix(name, catalogue):
            kind, method = "state", "catalogue"
        else:
            code, kind, method = None, "unknown", "unmapped"
        issues = [{"code": "country_unmapped", "detail": None}] if method == "unmapped" else []
        rows.append({"_id": name, "iso_code": code, "kind": kind, "method": method,
                     "reviewed": name in reviewed, "n_uses": uses[name],
                     "example": example.get(name, reviewed.get(name, {}).get("example")),
                     "issues": issues})  # fmt: skip
    bad = [r["_id"] for r in rows if r["kind"] not in KINDS]
    if bad:
        sys.exit(f"kind not in {KINDS}: {bad}")

    save(COUNTRY_NAMES, rows, scope={})
    by_method = Counter(r["method"] for r in rows)
    print(f"{len(rows)} names: " + ", ".join(f"{n} {m}" for m, n in by_method.most_common()))
    job_done("countries", names=len(rows), member_states=bool(ms_keys))
    unmapped = [r["_id"] for r in rows if r["method"] == "unmapped"]
    if unmapped:
        print(f"unmapped (no ISO3 in statements until reviewed): {unmapped}")


if __name__ == "__main__":
    main()
