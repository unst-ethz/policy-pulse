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

Scripts that collect the SC records for years 80–81 plus the catalogue's structured data on them,
find every vote event, cut out every statement, link statements to votes, map countries to ISO3 and
read stated positions. Output goes to `data/sc_meeting_records/` at the repo root (gitignored).
Run on all of 2025–26 (502 records); the manual checks the plan asks for are still to do.
Step 6 (reasons) has the guideline, the Label Studio tasks and the training labels (all of 2025,
labelled by Sonnet subagents, guideline v0.3); the sentence table and the labels are force-added to
git (`sc/README.md`, "Reason labels"). Model A is trained on all of 2025 (dev AP 0.68 against the
Sonnet labels); not yet run on test. **State, targets and next steps: `sc/REASON_STATUS.md`.**

| File | What it is |
|---|---|
| `sc/README.md` | **Start here.** How to run, every output file and column, known limits. |
| `sc/REASON_STATUS.md` | **State of the reason model** (step 6) on one page: targets against the state, data and labels, models and results, what we learned, open decisions, next steps. |
| `sc/RULES.md` | **Central list of the parsing rules:** the fixed words in the records that decide vote events, outcomes (adopted / failed / vetoed), before/after blocks, group statements and stated positions; the Charter voting rules behind them. |
| `sc/SOURCES.md` | Which field comes from the catalogue, which from the PDF, what the catalogue lacks, and the cross-checks between the two. |
| `sc/PECULIARITIES.md` | Every quirk of the catalogue, the downloads, the PDF layout and Council practice, with examples and how the code handles it. |
| `sc/GLOSSARY.md` | Every term used in the sc docs and plan (UN, catalogue, pipeline, model), in tables; plus the steps at a glance. |
| `sc/sources_flowchart.svg` | Flowchart: per step, what comes from the catalogue vs the PDF (drawn by `sc/flowchart.py`). |
| `sc/fetch.py` | Step 0: list meetings in the catalogue, download the PDFs, provenance manifest. |
| `sc/catalog.py` | Drafts, voting data and speech index from the catalogue (cached). |
| `sc/paragraphs.py` | PDF → paragraphs, in the GA 79 corpus format. |
| `sc/record.py` | What only the PDF tells: composition, statements, vote order, roll calls, before/after blocks. |
| `sc/count.py` | Step 1: merges record + catalogue, checks them against each other, writes the vote tables and `count_report.md`. |
| `sc/statements.py` | Step 2: every statement, with speaker, country, language and group. |
| `sc/countries.py` | Step 4: country names → ISO3 as a CSV to review; shared name helpers. |
| `sc/links.py` | Step 3: statement → vote event (before/after, scope), plus a CSV for the manual check. |
| `sc/positions.py` | Step 5: stated position by rules vs the recorded vote, plus a review file. |
| `sc/sentences.py` | Step 6 prep: the frozen, versioned sentence table and the train/dev/test split. |
| `sc/REASON_GUIDELINE.md` | Step 6: the labelling guideline (v0.3), with the decisions from the guideline checks and a change log. |
| `sc/labelstudio.py` | Step 6: Label Studio config and tasks (`check`, `check2`, `test`); converts exports into label rows. |
| `sc/label_agents.py` | Step 6: pre-labels by Claude Code subagents (prompt files, then `collect`). Runs, results and decisions: `sc/README.md`, "Reason labels". |
| `sc/reason_data.py`, `sc/reason_train.py` | Step 6: the Reason sentence classifier (model A): windows, zero-shot baseline, training, prediction. Needs `uv run --group reason`. Results: `sc/README.md`, "Reason classifier". |
| `sc/common.py` | Paths, symbol helpers, HTTP and catalogue search. |

## `legacy/`

Superseded, kept for reference. Everything still relevant is in the plan.

| File | What it is |
|---|---|
| `legacy/research_report_vote_motivations.md` | **Broader research**: inferring *motives* from UN votes and records: ideal points, text scaling, aid/sanctions and causal studies, network models, RAG (45 sources). The plan deliberately stops at stated reasons. |
| `legacy/research_report_justification_extraction.md` | **Broader research**: extracting *stated justifications*: related UN datasets (Sundström et al., Peez & Scherzinger, UNGA-DM, Lundgren's veto dataset), retrieval + LLM extraction + verifier pipeline, reason taxonomy, evaluation (21 sources). |
| `legacy/vote_rationale_approach.md` | The earlier GA-first design built on those two reports (tiers A–D, LLM span highlighting). Still the most detailed source on GA 79 specifics and on the app internals it checked (§2, §6, §7, §11). |

## History

The two broad research reports came first, then the GA-first approach, then the switch to the Security
Council in the plan, then the research brief as a review of that plan, now folded in. Then the first
code (`sc/`): steps 0–1 on a test subset, first from the PDFs alone, then restructured to take the
event skeleton from the catalogue and only statements and missing roll calls from the PDFs. Then steps 2–5 on
all of 2025–26, and step 6 up to the training labels: reason-model research, the frozen sentence
table, guideline v0.1 → v0.2 → v0.3 after Simon's review and the first check (kappa 0.40), Label
Studio tasks, then pre-labels by Claude Code subagents (Opus, Sonnet and Haiku on check 2; Sonnet
on 70 % of 2025). Then the first classifier: a `reason` dependency group with CUDA torch, the
zero-shot NLI baseline and model A (10, then 20 epochs).
