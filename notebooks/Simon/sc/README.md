# Security Council voting statements

This pipeline collects the meeting records of the UN Security Council for 2025–26. It finds each
vote and the statements before and after it. It then finds the sentences where a member explains
its vote. The prototype page `/sc-statements` in the Policy Pulse app shows the result.

All data is in MongoDB. The documents have the shapes that the team's data-layer plan gives for
the central database.

## Quick start

From `notebooks/Simon`:

```bash
docker run -d --name policy-pulse-mongo --restart unless-stopped -p 127.0.0.1:27017:27017 \
    -v policy-pulse-mongo-data:/data/db -v policy-pulse-mongo-config:/data/configdb \
    mongodb/mongodb-atlas-local:8.0.15                         # once: local MongoDB
uv run python -m sc.db                                         # once: validators, indexes
uv run python -m sc.db backup                                  # copy of the data no job can make again
uv run --with pymupdf python -m sc.ingest.fetch --subset all   # meeting list, PDFs
uv run python -m sc.ingest.catalog                             # catalogue data
uv run --with pymupdf python -m sc.ingest.paragraphs           # PDF → paragraphs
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
model weights and reports go to `data/sc_meeting_records/` (gitignored).

## Where the data is

| What | Where | Made again by the pipeline? |
|---|---|---|
| Meetings, statements, vote events, resolutions, catalogue | MongoDB | Yes (fetch → positions). Provisional records can change at the UN. |
| PDFs | `data/sc_meeting_records/pdf/` | Yes (`fetch`) |
| Reports: `check_report.md`, `check_findings.csv`, `count_report.md`, `links_review.csv`, `positions_review.md` | `data/sc_meeting_records/` | Yes |
| Labels (`sc_reason_labels`), frozen sentence table (`sc_reason_sentences`, `sc_reason_versions`) | MongoDB only | **No.** Not in git. Keep a backup. |
| Model checkpoints (`A25-e20-s3`: 710 MB) | `data/sc_meeting_records/reason/models/` | **No** (only on the machine that trained it; `train.py` gives similar, not equal, weights) |
| LLM label runs, Label Studio exports | `data/sc_meeting_records/reason/agent_runs/`, `label_exports/` | **No** |
| Backups | `data/sc_meeting_records/backup/<time>/<collection>.jsonl` | `python -m sc.db backup` |

On a new machine, the ingestion steps work without these files. `sc.reason.sentences`, `train` and
`predict` need the labels, the frozen table and the checkpoint from another machine (restore the
backup with `python -m sc.db restore <backup folder>` and copy `reason/models/`).

## Safety: ingestion guards, `sc.check`, backups

The pipeline has two parts that are separate:

- **Guards in the ingestion jobs** stop a job *before* it writes bad data:
  - `db.save(..., scope=…)` and `statements.py` stop if a run deletes more than 5 % (minimum 25)
    of the stored documents, or all of them. If you know that the deletion is correct (for example,
    a parser fix that removes text which is not body text), set `SC_ALLOW_DELETE=1` for that one run.
  - Labels (`sc_reason_labels`) are never deleted by a re-import: a label set can only grow.
  - `links.py` stops if a stored statement or vote event changed after the links were made. Run
    `statements` and `count` first.
  - `positions.py` stops if a link and its vote event do not agree on the draft or the meeting.
  - `reason/train.py predict` writes no score on a statement whose text or sentences changed.
  - Each job writes its finish time and counts to `sc_job_runs`.
- **`python -m sc.check`** reads all collections and writes nothing to them, except its own result
  (`sc_check_findings`, `sc_check_runs`, and in `data/sc_meeting_records/` the files
  `check_report.md` and `check_findings.csv`). It finds missing data, data in the wrong place, and jobs that are older than their inputs. Each code has a
  severity (`error`, `warn`, `info`); `check.CODES` and `ingest/SOURCES.md` give the meaning.
  A finding that a person examined and accepted goes into `check.ACCEPTED`, with a reason.
  The script returns exit code 1 if an error is not accepted (`--strict`: also a warning).
- **Backups.** `python -m sc.db backup` writes the collections that no job can make again (labels,
  the frozen sentence table, model runs, the reviewed country names) to
  `data/sc_meeting_records/backup/<time>/` as JSON lines. `backup --all` writes all SC
  collections. `python -m sc.db restore <folder>` adds the documents that are missing and does
  not change the documents that are there. Make a backup before a run that can delete data.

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
