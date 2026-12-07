# Security Council voting statements

This pipeline collects the meeting records of the UN Security Council for 2025–26. It finds each
vote and the statements before and after it. It then finds the sentences where a member explains
its vote. The prototype page `/sc-statements` in the Policy Pulse app shows the result.

All data is in MongoDB. The documents have the shapes that `data_layer_idea.md` plans for the
central database.

## Quick start

From `notebooks/Simon`:

```bash
docker run -d --name policy-pulse-mongo --restart unless-stopped -p 127.0.0.1:27017:27017 \
    -v policy-pulse-mongo-data:/data/db -v policy-pulse-mongo-config:/data/configdb \
    mongodb/mongodb-atlas-local:8.0.15                         # once: local MongoDB
uv run python -m sc.db                                         # once: validators, indexes
uv run --with pymupdf python -m sc.ingest.fetch --subset all   # meeting list, PDFs
uv run python -m sc.ingest.catalog                             # catalogue data
uv run --with pymupdf python -m sc.ingest.paragraphs           # PDF → paragraphs
uv run python -m sc.ingest.countries                           # country names → ISO3
uv run python -m sc.ingest.count                               # vote events, resolutions
uv run python -m sc.ingest.statements                          # statements, sentences
uv run python -m sc.ingest.links                               # statement → vote
uv run python -m sc.ingest.positions                           # stated votes
uv run --group reason python -m sc.reason.train predict --run A25-e20-s3 --split dev   # reason scores
```

To use another database, set `MONGODB_URI` and `MONGODB_DATABASE` (see `app/mongo.py`). PDFs,
model weights and reports go to `data/sc_meeting_records/` (gitignored).

## Files

| Area | File | What it does |
|---|---|---|
| Storage | `db.py` | Connects to MongoDB and names the collections. Gives the write helpers, the validators and the indexes. |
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
| `FIELD_DICTIONARY.md` | Every collection and field. Who writes what. |
| `GLOSSARY.md` | The terms used. |
| `PIPELINE_CONSOLIDATION.md` | Why the data has this shape. Status and open decisions. |
| `ingest/SOURCES.md` | Where each value comes from: catalogue or PDF. |
| `ingest/RULES.md` | The fixed words of the record that the parser reads. Known limits. |
| `ingest/PECULIARITIES.md` | The quirks of the sources and how the code handles them. |
| `reason/REASON_STATUS.md` | State, results and next steps of the reason model. |
| `reason/REASON_GUIDELINE.md` | The labelling rules. |
