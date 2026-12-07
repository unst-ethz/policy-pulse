"""MongoDB access of the SC pipeline: collection names, setup, and the write helper.

The connection is `app/mongo.py` (`MONGODB_URI`, `MONGODB_DATABASE`; the local database by
default). Every SC job reads and writes here. Each job writes only its own fields: `save()` for
documents a job owns whole, `$set` / `$unset` on the fields it owns otherwise.

    uv run python -m sc.db          # validators and indexes (once, and after a schema change)
    uv run python -m sc.db issues   # the flagged list: every SC document with an issue, by code

Every document type has an `issues` list ({code, detail}); the codes are in ingest/SOURCES.md.
"""

from __future__ import annotations

import sys
from collections import defaultdict

from pymongo import ASCENDING, ReplaceOne

from sc.common import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT))
from app.mongo import mongo_db as db  # noqa: E402

# Documents: the collections of data_layer_idea.md, with validators from schema.py.
MEETINGS = "meetings"
VOTE_EVENTS = "vote_events"
STATEMENTS = "statements"
RESOLUTIONS = "resolutions"  # shared with the GA job; the SC rows have source_dataset "SC"
# Pipeline data of the SC jobs: source caches, the parsed PDFs, the reviewed country names, the
# reason model's frozen sentence tables, labels and runs.
MARC_RECORDS = "sc_marc_records"  # full MARC records of drafts and voting data, unchanged
CATALOG_DRAFTS = "sc_catalog_drafts"
CATALOG_VOTES = "sc_catalog_votes"
CATALOG_SPEECHES = "sc_catalog_speeches"
MEETING_PAGES = "sc_meeting_pages"  # PDF text by page
MEETING_PARAGRAPHS = "sc_meeting_paragraphs"
COUNTRY_NAMES = "sc_country_names"  # reviewed by hand
REASON_SENTENCES = "sc_reason_sentences"  # frozen, one set per `version`
REASON_VERSIONS = "sc_reason_versions"  # manifest of each frozen version
REASON_LABELS = "sc_reason_labels"  # one set per `label_set`
REASON_RUNS = "sc_reason_runs"  # config, metrics and dev predictions of a model run

INDEXES = {
    VOTE_EVENTS: [[("meeting", ASCENDING)]],
    STATEMENTS: [[("meeting", ASCENDING)], [("derived.reason_run.run", ASCENDING)]],
    MEETING_PARAGRAPHS: [[("symbol", ASCENDING), ("para", ASCENDING)]],
    REASON_SENTENCES: [[("version", ASCENDING), ("sentence_id", ASCENDING)]],
    REASON_LABELS: [[("label_set", ASCENDING), ("sentence_id", ASCENDING)]],
}
UNIQUE = {MEETING_PARAGRAPHS, REASON_SENTENCES, REASON_LABELS}


def save(name: str, docs: list[dict], keep: tuple[str, ...] = (), scope: dict | None = None) -> int:
    """Writes whole documents that one job owns (replace by `_id`, insert if new).

    Args:
        name: The collection.
        docs: The documents, each with `_id`.
        keep: Fields that survive from the stored document (e.g. `inserted_at`).
        scope: If given, stored documents in this scope that are not in `docs` are deleted (e.g. the
            statements of the re-parsed meetings).

    Returns:
        The number of documents written.
    """
    ids = [d["_id"] for d in docs]
    old = {}
    if keep and ids:
        found = db()[name].find({"_id": {"$in": ids}}, dict.fromkeys(keep, 1))
        old = {d.pop("_id"): d for d in found}
    ops = [ReplaceOne({"_id": d["_id"]}, {**d, **old.get(d["_id"], {})}, upsert=True) for d in docs]
    if ops:
        db()[name].bulk_write(ops, ordered=False)
    if scope is not None:
        db()[name].delete_many({**scope, "_id": {"$nin": ids}})
    return len(ops)


def clear(fields: list[str], where: dict | None = None) -> None:
    """Removes a job's fields from the SC statements before the job writes them again.

    `fields` are paths such as `derived.links` or `sentences.$[].mentions`; `where` limits the
    statements (default: all). An emptied `derived` is removed too.
    """
    sc = {"source_dataset": "SC"}
    db()[STATEMENTS].update_many({**sc, **(where or {})}, {"$unset": dict.fromkeys(fields, "")})
    db()[STATEMENTS].update_many({**sc, "derived": {}}, {"$unset": {"derived": ""}})


def setup() -> None:
    """Installs the validators of the four document collections and the indexes.

    Only for the local database. In the central database `undl-ingest` owns the validators (and
    `resolutions` also holds the GA rows): there the SC fields go into its `collections.py`.
    """
    from sc.schema import COLLECTIONS, mongo_schema  # noqa: PLC0415 (only setup needs pydantic)

    existing = set(db().list_collection_names())
    for name, model in COLLECTIONS.items():
        validator = {"$jsonSchema": mongo_schema(model)}
        if name not in existing:
            db().create_collection(name, validator=validator)
        else:
            db().command("collMod", name, validator=validator)
    for name, keys in INDEXES.items():
        for key in keys:
            db()[name].create_index(key, unique=name in UNIQUE and len(key) > 1)
    print(f"validators and indexes ready in {db().name}")


MAX_LISTED = 25  # ids printed per issue code


def flagged() -> None:
    """Prints the flagged list: every SC document with an issue, grouped by collection and code."""
    sc = {"source_dataset": "SC"}
    sources = [(name, sc) for name in (MEETINGS, VOTE_EVENTS, STATEMENTS, RESOLUTIONS)]
    for name, where in [*sources, (COUNTRY_NAMES, {})]:
        by_code = defaultdict(list)
        for d in db()[name].find({**where, "issues.0": {"$exists": True}}, ["issues"]):
            for i in d["issues"]:
                by_code[i["code"]].append(d["_id"] + (f" ({i['detail']})" if i["detail"] else ""))
        for code, ids in sorted(by_code.items()):
            print(f"{name} · {code} ({len(ids)})")
            print("".join(f"  {x}\n" for x in ids[:MAX_LISTED]), end="")
            if len(ids) > MAX_LISTED:
                print(f"  … and {len(ids) - MAX_LISTED} more")


if __name__ == "__main__":
    flagged() if sys.argv[1:] == ["issues"] else setup()
