# Security Council voting statements

This pipeline collects the meeting records of the UN Security Council for 2025–26. It finds each
vote and the statements before and after it. It then finds the sentences where a member explains
its vote. The prototype page `/sc-statements` in the Policy Pulse app shows the result.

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
   - Run all the steps of the Quick start. This builds all the data again, except the labels and
     the frozen sentence table. Without them, there are no reason scores.
   - Or restore a backup from a person who has the data. They run
     `uv run python -m sc.db backup --all` and give you the folder. You run
     `uv run python -m sc.db restore <folder>`. This is faster and gives you all the data.

Some steps need packages that a plain `uv sync` does not install. The Quick start commands give
them:

- `--group notebooks` (`fetch`, `paragraphs`): pymupdf, locked at 2.2. Keep that version: a new
  one can change the extracted text, and the frozen sentence table must keep its text.
- `--group reason` (`sc.reason.train` only): torch, transformers and scikit-learn. On Linux and
  Windows, torch comes with CUDA 12.6 (a large download on the first run). A plain `uv sync`
  removes the group again; the next `uv run --group reason` installs it again.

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
uv run python -m sc.reason.sentences                           # the frozen sentence table still matches
uv run --group reason python -m sc.reason.train predict --run A25-e20-s3 --split dev   # reason scores
uv run python -m sc.check                                      # cross-checks; exit 1 on an error
```

Run the steps in this order. Stop at the first step that fails: a later step on part of the data
gives wrong data that looks correct. In a shell chain, use `&&` and not `;`.

To use another database, set `MONGODB_URI` and `MONGODB_DATABASE` (see `app/mongo.py`). PDFs,
model weights and reports go to `data/sc_meeting_records/` at the repo root (gitignored;
`SC_DATA_DIR` changes it).

**The model checkpoint is not in git.** Right now, you must copy it by hand. Before you run
`sc.reason.train predict`, put the folder `A25-e20-s3/` (`encoder/` and `head.pt`, 710 MB) into
`data/sc_meeting_records/reason/models/`. Without it, the statements get no reason scores. The
ingestion steps do not need it.

## Where the data is

| What | Where | Made again by the pipeline? |
|---|---|---|
| Meetings, statements, vote events, resolutions, catalogue | MongoDB | Yes (fetch → positions). Provisional records can change at the UN. |
| PDFs | `data/sc_meeting_records/pdf/` | Yes (`fetch`) |
| Reports: `check_report.md`, `check_findings.csv`, `count_report.md`, `links_review.csv`, `positions_review.md` | `data/sc_meeting_records/` | Yes |
| Labels (`sc_reason_labels`), frozen sentence table (`sc_reason_sentences`, `sc_reason_versions`) | MongoDB only | **No.** Not in git. Keep a backup. |
| Model checkpoints (`A25-e20-s3`: 710 MB) | `data/sc_meeting_records/reason/models/` | **No** (only on the machine that trained it; `train.py` gives similar, not equal, weights) |
| Label Studio tasks and config (`*_tasks.json`, `*.manifest.json`, `config.xml`) | `data/sc_meeting_records/reason/labelstudio/` | In git. `python -m sc.reason.labelstudio tasks` writes them. |
| LLM label runs, Label Studio exports (`project-*.json`) | `data/sc_meeting_records/reason/agent_runs/`, `labelstudio/exports/` | **No** (gitignored) |
| Backups | `data/sc_meeting_records/backup/<time>/<collection>.jsonl` | `python -m sc.db backup` |

On a new machine, the ingestion steps work without these files. `sc.reason.sentences`, `train` and
`predict` need the labels, the frozen table and the checkpoint from another machine (restore the
backup with `python -m sc.db restore <backup folder>` and copy `reason/models/`, see Setup).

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
| Reason model | `reason/sentences.py` | Freezes the sentence table that labels point to. Checks it on every run. |
| Reason model | `reason/labelstudio.py` | Makes Label Studio tasks and reads the labels back. |
| Reason model | `reason/label_agents.py` | Lets Claude subagents pre-label sentences. Never the test set. |
| Reason model | `reason/data.py` | Turns labels and sentences into model input. |
| Reason model | `reason/train.py` | Trains the classifier, reports results, and writes scores into the statements. |
| App | `app/mongo.py` | Gives the database connection to the pipeline and the page. |
| App | `app/pages/sc_statements_page.py` | Shows each vote with the reasons that members state. |

## Docs

| File | Content |
|---|---|
| `FIELD_DICTIONARY.md` | Every collection and field. The merge status. Who writes what. |
| `ingest/SOURCES.md` | Where each value comes from: catalogue or PDF. The cross-checks and the `sc.check` codes. |
| `ingest/RULES.md` | How the parser reads a record: the fixed words it looks for, what each decides, known limits. |
| `reason/REASON_GUIDELINE.md` | How to label a sentence as a reason. The Label Studio steps. |
| `reason/REASON_STATUS.md` | The status of the reason model: data, runs, results, next steps. |
