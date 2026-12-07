# Security Council voting statements

This pipeline collects the meeting records of the UN Security Council for 2025–26. It finds each
vote and the statements before and after it. The prototype page `/sc-statements` in the Policy
Pulse app shows the result.

The model that finds the sentences where a member explains its vote (`sc/reason/`, with its labels
and Label Studio files) is on the branch `simon.sc_reason`. On this branch, the page shows
"[no model output]" for a statement that has no model scores in MongoDB.

All data is in MongoDB. The documents have the shapes that the team's data-layer plan gives for
the central database.

## Setup

The pipeline uses the root `pyproject.toml` and `uv.lock` of the repo. It has no project of its
own.

1. **Do the app setup first** (repo `README.md`: `uv sync`, `uv run init-env`). The step
   `sc.ingest.countries` reads the Postgres table `member_states`. If Postgres does not run, the
   step does not stop, but about 160 country names get no ISO3 code.
2. **Start MongoDB** with the `docker run` command below, once. `init-env` and
   `docker-compose.yml` do not start MongoDB. Without MongoDB, the app still works, but the page
   `/sc-statements` shows "not found".
3. **Run `uv run python -m sc.db`** once. It installs the validators and indexes.
4. **Get the data.** There are two ways:
   - Run all the steps of the Quick start. This builds all the data again.
   - Or restore a backup from a person who has the data. They run
     `uv run python -m sc.db backup --all` and give you the folder. You run
     `uv run python -m sc.db restore <folder>`. This is faster and gives you all the data.

The steps `fetch` and `paragraphs` need pymupdf, which a plain `uv sync` does not install. The
Quick start commands give it with `--group notebooks` (locked at 2.2). Keep that version: a new
one can change the extracted text.

## Quick start

From `notebooks/Simon`:

```bash
docker run -d --name policy-pulse-mongo --restart unless-stopped -p 127.0.0.1:27017:27017 \
    -v policy-pulse-mongo-data:/data/db -v policy-pulse-mongo-config:/data/configdb \
    mongodb/mongodb-atlas-local:8.0.15                         # once: local MongoDB
uv run python -m sc.db                                         # once: validators, indexes
uv run python -m sc.db backup                                  # copy of the data no job can make again
uv run --group notebooks python -m sc.ingest.fetch --subset all # meeting list, PDFs
uv run python -m sc.ingest.catalog                             # catalogue data
uv run --group notebooks python -m sc.ingest.paragraphs        # PDF → paragraphs
uv run python -m sc.ingest.countries                           # country names → ISO3
uv run python -m sc.ingest.count                               # vote events, resolutions
uv run python -m sc.ingest.statements                          # statements, sentences
uv run python -m sc.ingest.links                               # statement → vote
uv run python -m sc.ingest.positions                           # stated votes
uv run python -m sc.check                                      # cross-checks; exit 1 on an error
```

Run the steps in this order. Stop at the first step that fails: a later step on part of the data
gives wrong data that looks correct. In a shell chain, use `&&` and not `;`.

To use another database, set `MONGODB_URI` and `MONGODB_DATABASE` (see `app/mongo.py`). PDFs
and reports go to `data/sc_meeting_records/` at the repo root (gitignored; `SC_DATA_DIR` changes
it).

## Where the data is

| What | Where | Made again by the pipeline? |
|---|---|---|
| Meetings, statements, vote events, resolutions, catalogue | MongoDB | Yes (fetch → positions). Provisional records can change at the UN. |
| PDFs | `data/sc_meeting_records/pdf/` | Yes (`fetch`) |
| Reports: `check_report.md`, `check_findings.csv`, `count_report.md`, `links_review.csv`, `positions_review.md` | `data/sc_meeting_records/` | Yes |
| Backups | `data/sc_meeting_records/backup/<time>/<collection>.jsonl` | `python -m sc.db backup` |

## Files

| Area | File | What it does |
|---|---|---|
| Storage | `db.py` | Connects to MongoDB and names the collections. Gives the write helpers (with the delete guard), the validators, the indexes, `job_done`, and backup and restore. |
| Storage | `schema.py` | Describes the fields of the four main collections: meetings, vote events, statements and resolutions. MongoDB uses it to refuse bad data, and the field dictionary is made from it. |
| Shared | `common.py` | Holds paths and helpers for symbols, ids and dates. |
| Shared | `splitter.py` | Cuts a statement into sentences. All steps use this one splitter. |
| Ingestion | `ingest/fetch.py` | Lists the meetings in the UN catalogue and downloads their PDFs. |
| Ingestion | `ingest/catalog.py` | Gets drafts, votes and the speech index from the UN catalogue. |
| Ingestion | `ingest/paragraphs.py` | Cuts each PDF into paragraphs. |
| Ingestion | `ingest/record.py` | Reads a meeting record: members, speakers, votes, roll calls. Other steps use it. |
| Ingestion | `ingest/countries.py` | Maps country names as printed to ISO3 codes. A person reviews the result. |
| Ingestion | `ingest/count.py` | Builds the vote events and the SC resolutions. Writes a report with checks. |
| Ingestion | `ingest/statements.py` | Builds one document per statement, with speaker, country and sentences. |
| Ingestion | `ingest/links.py` | Links each statement to the votes it speaks about. |
| Ingestion | `ingest/positions.py` | Finds the vote a member says it cast, and compares it with the real vote. |
| Ingestion | `ingest/marc.py` | Talks to the UN catalogue API. |
| Checks | `check.py` | Cross-checks all collections (read-only) and writes a report of errors and missing data. |
| App | `app/mongo.py` | Gives the database connection to the pipeline and the page. |
| App | `app/pages/sc_statements_page.py` | Shows each vote with the reasons that members state. |

## Docs

| File | Content |
|---|---|
| `FIELD_DICTIONARY.md` | Every collection and field. The merge status. Who writes what. |
| `ingest/SOURCES.md` | Where each value comes from: catalogue or PDF. The cross-checks and the `sc.check` codes. |
| `ingest/RULES.md` | How the parser reads a record: the fixed words it looks for, what each decides, known limits. |
