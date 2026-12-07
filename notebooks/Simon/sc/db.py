"""MongoDB access of the SC pipeline: collection names, setup, and the write helper.

The connection is `app/mongo.py` (`MONGODB_URI`, `MONGODB_DATABASE`; the local database by
default). Every SC job reads and writes here. Each job writes only its own fields: `save()` for
documents a job owns whole, `$set` / `$unset` on the fields it owns otherwise.

    uv run python -m sc.db          # validators and indexes (once, and after a schema change)
    uv run python -m sc.db issues   # the flagged list: every SC document with an issue, by code
    uv run python -m sc.db backup   # copy the data that cannot be made again to JSON Lines files
    uv run python -m sc.db backup --all       # copy every SC collection (only the SC rows)
    uv run python -m sc.db restore <folder>   # insert the missing documents from a backup

Every document type has an `issues` list ({code, detail}); the codes are in ingest/SOURCES.md.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from bson import json_util
from pymongo import ASCENDING, InsertOne, ReplaceOne
from pymongo.errors import BulkWriteError

from sc.common import DATA_DIR, REPO_ROOT

sys.path.insert(0, str(REPO_ROOT))
from app.mongo import mongo_db as db  # noqa: E402

# Documents: the collections of the team's data-layer plan, with validators from schema.py.
MEETINGS = "meetings"
VOTE_EVENTS = "vote_events"
STATEMENTS = "statements"
RESOLUTIONS = "resolutions"  # shared with the GA job; the SC rows have source_dataset "SC"
# The document collections that the central database shares with the GA job.
SHARED = (MEETINGS, VOTE_EVENTS, STATEMENTS, RESOLUTIONS)
SC_ROWS = {"source_dataset": "SC"}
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
JOB_RUNS = "sc_job_runs"  # the last successful run of each job (sc.check finds stale outputs)
CHECK_FINDINGS = "sc_check_findings"  # the findings of the last `python -m sc.check`
CHECK_RUNS = "sc_check_runs"  # one summary per check run

INDEXES = {
    VOTE_EVENTS: [[("meeting", ASCENDING)]],
    STATEMENTS: [[("meeting", ASCENDING)], [("derived.reason_run.run", ASCENDING)]],
    MEETING_PARAGRAPHS: [[("symbol", ASCENDING), ("para", ASCENDING)]],
    REASON_SENTENCES: [[("version", ASCENDING), ("sentence_id", ASCENDING)]],
    REASON_LABELS: [[("label_set", ASCENDING), ("sentence_id", ASCENDING)]],
}
UNIQUE = {MEETING_PARAGRAPHS, REASON_SENTENCES, REASON_LABELS}
# Data that no job can make again: human and agent labels, reviewed country names, the frozen
# sentence tables and the model runs. `backup` copies these by default.
IRREPLACEABLE = (REASON_LABELS, REASON_SENTENCES, REASON_VERSIONS, REASON_RUNS, COUNTRY_NAMES)
BACKUP_DIR = DATA_DIR / "backup"
# A job may delete at most this share of the stored documents in its scope (see save()). Set
# SC_ALLOW_DELETE=1 to permit more, for example after the source really lost documents.
MAX_DELETE_SHARE = 0.05
MIN_DELETE_COUNT = 25


class DeleteGuard(RuntimeError):
    """A write would delete more stored documents than MAX_DELETE_SHARE allows."""


def guard_delete(
    name: str,
    n_delete: int,
    n_stored: int,
    max_share: float = MAX_DELETE_SHARE,
    min_count: int = MIN_DELETE_COUNT,
) -> None:
    """Stops a job that would delete too many stored documents (a failed parse, an empty search).

    A write may delete up to `max_share` of the scope or up to `min_count` documents, whichever is
    more, but never the whole scope. A small scope (the paragraphs of one meeting) can lose a few
    documents in a correct re-parse.

    Args:
        name: The collection, for the message.
        n_delete: Documents the write would delete.
        n_stored: Documents stored in the same scope.
        max_share: The share that may go without SC_ALLOW_DELETE=1.
        min_count: The number that may go without SC_ALLOW_DELETE=1. 0 with max_share 0: none.
    """
    if n_delete == 0 or os.environ.get("SC_ALLOW_DELETE") == "1":
        return
    if n_delete > max(max_share * n_stored, min_count) or n_delete == n_stored:
        raise DeleteGuard(
            f"{name}: the write would delete {n_delete} of {n_stored} stored documents "
            f"(limit {max_share:.0%} or {min_count}). Find the cause; if the deletion is correct, "
            "run again with SC_ALLOW_DELETE=1."
        )


def save(
    name: str,
    docs: list[dict],
    keep: tuple[str, ...] = (),
    scope: dict | None = None,
    max_delete: float = MAX_DELETE_SHARE,
    min_delete: int = MIN_DELETE_COUNT,
) -> int:
    """Writes whole documents that one job owns (replace by `_id`, insert if new).

    Args:
        name: The collection.
        docs: The documents, each with `_id`.
        keep: Fields that survive from the stored document (e.g. `inserted_at`).
        scope: If given, stored documents in this scope that are not in `docs` are deleted (e.g. the
            statements of the re-parsed meetings).
        max_delete: The share of the scope that the write may delete (guard_delete). It is
            checked before anything is written.
        min_delete: The number of documents that the write may delete in any case.

    Returns:
        The number of documents written.
    """
    ids = [d["_id"] for d in docs]
    if scope is not None:
        n_stored = db()[name].count_documents(scope)
        n_delete = db()[name].count_documents({**scope, "_id": {"$nin": ids}})
        guard_delete(name, n_delete, n_stored, max_delete, min_delete)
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


def job_done(job: str, **counts) -> None:
    """Records the end of a successful job run (`sc_job_runs`, `_id` = job), with its counts."""
    from sc.common import now  # noqa: PLC0415

    db()[JOB_RUNS].replace_one({"_id": job}, {"finished_at": now(), "counts": counts}, upsert=True)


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


def backup(names: tuple[str, ...] | None = None) -> Path:
    """Copies collections to `BACKUP_DIR/<time>/<collection>.jsonl` (MongoDB extended JSON).

    Of the SHARED collections, only the SC rows are copied (the GA rows belong to the GA job).

    Args:
        names: The collections; default IRREPLACEABLE.

    Returns:
        The folder of the backup.
    """
    out = BACKUP_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    for name in names or IRREPLACEABLE:
        n = 0
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for d in db()[name].find(SC_ROWS if name in SHARED else {}).sort("_id", 1):
                f.write(json_util.dumps(d, json_options=json_util.CANONICAL_JSON_OPTIONS) + "\n")
                n += 1
        print(f"  {name}: {n}")
    print(f"backup -> {out}")
    return out


def restore(folder: Path) -> None:
    """Inserts the documents of a backup that the database does not have. Never overwrites."""
    for path in sorted(folder.glob("*.jsonl")):
        docs = [json_util.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        have = {d["_id"] for d in db()[path.stem].find({}, {"_id": 1})}
        ops = [InsertOne(d) for d in docs if d["_id"] not in have]
        inserted = len(ops)
        if ops:
            try:
                db()[path.stem].bulk_write(ops, ordered=False)
            except BulkWriteError as e:
                inserted = e.details["nInserted"]
                print(f"  {path.stem}: {len(e.details['writeErrors'])} documents refused")
        print(f"  {path.stem}: {inserted} inserted, {len(docs) - len(ops)} already there")


def all_sc_collections() -> tuple[str, ...]:
    """Returns every collection that holds SC data (the documents and the sc_ pipeline data)."""
    names = db().list_collection_names()
    return tuple(
        sorted(
            n
            for n in names
            if n.startswith("sc_") or n in SHARED
        )
    )


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["issues"]:
        flagged()
    elif cmd[:1] == ["backup"]:
        backup(all_sc_collections() if "--all" in cmd else None)
    elif cmd[:1] == ["restore"] and len(cmd) == 2:
        restore(Path(cmd[1]))
    else:
        setup()
