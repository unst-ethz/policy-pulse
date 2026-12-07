# notebooks/Simon

Planning notes and first code for the **vote rationale** feature: show, next to a vote, what a
delegation said on the record about it, in its own words with a link to the record. Plus one note on
how the app's features are built. Start with the plan.

## Current

| File | What it is |
|---|---|
| `vote_rationale_decisions.md` | **The plan.** Security Council years 80–81 first, GA as a second track. What we show, the choices and why, how records are linked to votes, the reason model, guards, integration into the app, execution steps, open questions. Self-contained. |
| `research_brief_sc_vote_explanations.md` | Literature review of the SC plan (37 numbered sources). Its refinements are folded into the plan; keep it for the evidence behind them. |
| `sc_meeting_records.md` | Where to get SC meeting records (Digital Library, MARC API, documents.un.org) with download code. The scripts in `sc/` build on it. |
| `ga79_meeting_records_corpus.md` | Description of the GA session 79 corpus (speeches, resolutions, meeting paragraphs), its gaps and parse quality. Needed for the GA second track. |
| `reason_model_research.md` | Research behind the reason model (step 6): base model, NLI start, pretraining, distillation, training recipe, calibration; sources checked. The plan's "Reason model" section uses it. |
| `feature_structure.md` | How Policy Pulse features are built (pages, `layout` + `register_callbacks()`, shared filter store, data singletons). Read before adding the UI. |

## `sc/`: Execution steps 0–6

Code and docs that collect the SC records for years 80–81 plus the catalogue's data, find every vote
event, cut out and link every statement, read stated votes, and train the reason model. All data
is in MongoDB (local by default, see `app/mongo.py`), in the shape of the planned documents. PDFs,
model weights and reports go to `data/sc_meeting_records/` at the repo root (gitignored). Run on
all of 2025–26 (502 records); the manual checks the plan asks for are still to do.

| Path | What it is |
|---|---|
| `sc/README.md` | **Start here.** What the pipeline does, how to run it, and every file in one table. |
| `sc/ingest/` | Data wrangling (steps 0–5). Docs: `RULES.md` (parsing rules), `SOURCES.md` (catalogue or PDF), `PECULIARITIES.md` (quirks of the sources). |
| `sc/reason/` | The reason model (step 6). Docs: `REASON_STATUS.md` (**state, targets, next steps**), `REASON_GUIDELINE.md` (labelling rules). |
| `sc/common.py`, `sc/splitter.py` | Shared: paths and I/O; the sentence splitter. |
| `sc/db.py`, `sc/schema.py` | MongoDB, where all SC data is stored: collections, the write helpers; the shapes of the four documents (validators). |
| `sc/FIELD_DICTIONARY.md` | Every field of every file. The document part is generated from `schema.py`. |
| `sc/GLOSSARY.md` | Every term used in the sc docs and plan, in tables. |
| `sc/PIPELINE_CONSOLIDATION.md` | The pipeline files now have the shape of the MongoDB documents (`data_layer_idea.md`): joint names, sentences inside statements, steps (done 1–8), **decisions still to agree with Janic**. Replaces `legacy/data_layer_sc_suggestion.md`. |

## `legacy/`

Superseded, kept for reference. Everything still relevant is in the plan.

| File | What it is |
|---|---|
| `legacy/research_report_vote_motivations.md` | **Broader research**: inferring *motives* from UN votes and records: ideal points, text scaling, aid/sanctions and causal studies, network models, RAG (45 sources). The plan deliberately stops at stated reasons. |
| `legacy/research_report_justification_extraction.md` | **Broader research**: extracting *stated justifications*: related UN datasets (Sundström et al., Peez & Scherzinger, UNGA-DM, Lundgren's veto dataset), retrieval + LLM extraction + verifier pipeline, reason taxonomy, evaluation (21 sources). |
| `legacy/data_layer_sc_suggestion.md` | The first SC data-layer suggestion (27 Nov 2026), replaced by `sc/PIPELINE_CONSOLIDATION.md`. |
| `legacy/vote_rationale_approach.md` | The earlier GA-first design built on those two reports (tiers A–D, LLM span highlighting). Still the most detailed source on GA 79 specifics and on the app internals it checked (§2, §6, §7, §11). |

## History

Two broad research reports, then the GA-first approach, then the switch to the Security Council in the
plan; the research brief reviewed that plan. Then the code in `sc/`: steps 0–5 on all of 2025–26, and
step 6 up to a first classifier (model A, trained on all of 2025).
