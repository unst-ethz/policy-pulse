# Security Council meeting records: Execution steps 0–6

Scripts for Execution steps 0–5 of `../vote_rationale_decisions.md`, run on the Council's years
80–81 (2025–26): collect the verbatim meeting records (`S/PV`) and the catalogue's structured data on
them (0), find every vote event and count the statements around it (1), cut out every statement
(2), link statements to votes (3), map country names to ISO3 (4), and read the position a
delegation states about its vote, checked against its recorded vote (5).

Docs: `ingest/RULES.md` (the fixed words and the Charter voting rules), `ingest/SOURCES.md` (catalogue
or PDF, with a diagram), `ingest/PECULIARITIES.md` (every quirk of the sources and how the code handles it),
`GLOSSARY.md` (terms), `reason/REASON_GUIDELINE.md` and `reason/REASON_STATUS.md` (step 6). The file layout
follows the GA 79 corpus (`../ga79_meeting_records_corpus.md`); the vote tables use the column names of
the library's SC voting dataset and the app's `resolution_outcomes` / `resolution_votes`.

## Layout

```
sc/
  common.py, splitter.py   shared: paths and I/O, the sentence splitter
  ingest/                  data wrangling: catalogue + PDF → tables (steps 0–5), with RULES.md,
                           SOURCES.md, PECULIARITIES.md
  reason/                  the Reason model (step 6): sentence table, labelling, training,
                           with REASON_GUIDELINE.md and REASON_STATUS.md
../../../app/pages/sc_statements_page.py   the prototype page (reads the tables, never writes)
```

Run every script from `notebooks/Simon` as a module (`python -m sc.ingest.count`). `ingest` does
not import from `reason`; the page does not import from `notebooks/`.

## Scripts

| Script | Does | Reads | Writes |
|---|---|---|---|
| `ingest/fetch.py` | step 0: list meetings in the catalogue, download PDFs | catalogue, documents.un.org | `meetings.jsonl`, `pdf/` |
| `ingest/catalog.py` | drafts, voting data, speech index from the catalogue | catalogue | `catalog_*.jsonl`, `catalog/raw/` (cache) |
| `ingest/paragraphs.py` | PDF → paragraphs | `pdf/` | `meeting_records.jsonl`, `meeting_paragraphs.jsonl` |
| `ingest/record.py` | (module) what only the PDF tells: composition, statements, vote order, roll calls, before/after blocks | paragraphs | — |
| `ingest/count.py` | step 1: merge record + catalogue, check, count | all of the above | `vote_events.jsonl`, `event_votes.jsonl`, `count_report.md` |
| `ingest/statements.py` | step 2: every statement, with speaker, country, language, group | paragraphs, speech index | `statements.jsonl` |
| `ingest/countries.py` | step 4: names as printed → ISO3, for review (+ shared name helpers) | statements, roll calls, member_states, catalogue | `country_names.csv` |
| `ingest/links.py` | step 3: statement → vote event, before/after, scope | records, `vote_events`, `statements`, `country_names.csv` | `statement_links.jsonl`, `links_review.csv` |
| `ingest/positions.py` | step 5: stated position by rules vs the recorded vote | `statement_links`, `statements`, `event_votes` | `statement_positions.jsonl`, `positions_review.md` |
| `reason/sentences.py` | step 6: **frozen, versioned** sentence table and train/dev/test split; never overwrites a version | `statement_links`, `statements` | `reason/sentences_v<N>.jsonl` (+ manifest, sample) |
| `reason/labelstudio.py` | step 6: Label Studio config and task files; `convert` turns an export into label rows | `reason/sentences_v1.jsonl`, `REASON_GUIDELINE.md` | `reason/labelstudio/`, `reason/labels/human_<set>.jsonl` |
| `reason/label_agents.py` | step 6: pre-labels by Claude Code subagents (`prompts`, then `collect`); never the `test` set | `reason/sentences_v1.jsonl`, task files, guideline | `reason/labels/agent_*.jsonl`, `reason/labels/agent_runs/` |
| `reason/data.py` | step 6: labels + sentence table → token windows for the classifier | `reason/sentences_v1.jsonl`, labels | |
| `reason/train.py` | step 6: classifier (model A): `zeroshot`, `train`, `predict`, `report`; needs `--group reason` | windows from `data.py` | `reason/runs/`, `reason/models/` |
| `common.py` | paths, symbol helpers, JSON Lines I/O (shared) | | |
| `splitter.py` | the one sentence splitter (shared by `count`, `positions` and `reason/sentences`) | | |
| `ingest/marc.py` | (module) HTTP session and catalogue search | | |

## Run

From `notebooks/Simon` (`pymupdf` is pulled in ad hoc; not yet in `pyproject.toml`):

```bash
uv run --with pymupdf python -m sc.ingest.fetch --subset test   # Feb 2025 + Jan 2026 (39 records)
uv run python -m sc.ingest.catalog                              # years 80 81, cached
uv run --with pymupdf python -m sc.ingest.paragraphs
uv run python -m sc.ingest.count                                # step 1, offline from here on
uv run python -m sc.ingest.statements                           # step 2
uv run python -m sc.ingest.countries                            # step 4 (needs statements + roll calls)
uv run python -m sc.ingest.links                                # step 3 (needs country codes)
uv run python -m sc.ingest.positions                            # step 5
```

Step 4 runs before step 3 because links carry country codes. `countries.py` keeps every row you
mark `reviewed = yes` in `country_names.csv`; re-run `links.py` and `positions.py` after reviewing.

`fetch.py`: `--years 80 81`, `--subset test|all`, `--symbols S/PV.9866 …`, `--limit N`,
`--refresh-provisional`; re-runs only download what is not on disk. `catalog.py`: `--years`,
`--refresh`. Output goes to `data/sc_meeting_records/` at the repo root (gitignored); `SC_DATA_DIR`
overrides it. All tables are JSON Lines: `pd.read_json(path, lines=True)`.

## Files

| File | One row per | Key |
|---|---|---|
| `meetings.jsonl` | meeting record (manifest + provenance) | `symbol` |
| `catalog_drafts.jsonl` | draft resolution or amendment in the catalogue | `draft` |
| `catalog_votes.jsonl` | catalogue voting record (country votes nested in `votes`) | `undl_id` |
| `catalog_speeches.jsonl` | speech index entry: speaker at a meeting | `undl_id` |
| `meeting_records.jsonl` | meeting record, raw text per page | `symbol` |
| `meeting_paragraphs.jsonl` | paragraph of a meeting record | `symbol` + `para` |
| `vote_events.jsonl` | vote event: procedural motion, amendment or draft | `event_id` |
| `event_votes.jsonl` | Council member's vote in one event | `event_id` + `ms_code` |
| `count_report.md` | go/no-go numbers per Council year, cross-checks, flagged events | |
| `statements.jsonl` | statement (speaker turn, President's remarks, national statement) | `statement_id` |
| `country_names.csv` | country name as printed, with ISO3 and how it was mapped (reviewed by hand) | `name` |
| `statement_links.jsonl` | link of a statement to a vote event | `link_id` |
| `links_review.csv` | statement + before/after block, for the manual check of links | `statement_id` + `block` |
| `statement_positions.jsonl` | stated position for a member's link, vs the recorded vote | `link_id` |
| `positions_review.md` | summary + every stated position that differs from the vote | |

`symbol` is the meeting record's symbol as documents.un.org writes it: `S/PV.9866`,
`S/PV.9908(Resumption1)`. Open any document at `https://docs.un.org/<symbol>`.

## Columns

`meetings.jsonl`: `undl_id` (catalogue id), `symbol`, `symbol_marc` (as catalogued), `year` (80 =
2025), `meeting_number`, `resumption`, `date`, `title`, `agendas`, `source_url`, `pdf_path`, `status`
(`downloaded` / `missing` / `error`), `record_type` (`verbatim` / `communiqué` for private meetings),
`provisional`, `n_pages`, `text_sha256` (changes when a record is corrected), `downloaded_at`, `checked_at`.

`meeting_paragraphs.jsonl` (as in the GA corpus): `symbol`, `para`, `page`, `style` (`bold` heading,
`italic` narration, `regular`), `lead_bold` (speaker name a paragraph opens with), `kind` (`front
matter`, `text`, `vote label` / `vote list`), `is_footnote`, `boxes` (page, x0, y0, x1, y1; two when a
paragraph runs over a page break), `text`. Headers and footers removed.

`vote_events.jsonl`:

| Column | Meaning |
|---|---|
| `event_id` | `<meeting>#<event_seq>`, e.g. `S/PV.9866#7` |
| `undl_id` | catalogue voting record (empty if the catalogue has none) |
| `meeting`, `event_seq`, `date`, `year` | where and when |
| `event_type` | `draft`, `amendment`, `procedural` (e.g. a rule 33 motion to adjourn) or `other` |
| `draft`, `amends` | symbol put to the vote; for an amendment, the draft it amends |
| `resolution`, `outcome` | `S/RES/2774(2025)` if adopted; `adopted` / `failed` / `vetoed` |
| `description`, `agenda`, `sponsors` | the catalogue's title, agenda item and sponsors |
| `modality`, `total_yes/no/abstentions/non_voting/ms`, `vote_note` | as in the library dataset |
| `vote_source` | `catalogue` (voting data) or `record` (roll call in the PDF) |
| `vetoed_by` | ISO3 of permanent members voting no on a vetoed text |
| `cluster`, `cluster_size` | votes with no Council speaker in between (amendments, then the draft) |
| `first_para`, `last_para` | President's call to vote … announced result |
| `n_statements_before` / `_after` | Council-member statements before the first / after the last vote of the cluster |
| `n_nonmember_statements`, `n_president_national` | invited non-members (no vote); President "in my capacity as the representative of …" |
| `before_announced` | President announced "statements before the voting" |
| `n_sentences_after` | sentences in member statements after the vote: the pool for reason labelling |
| `speakers_before`, `speakers_after` | affiliations as printed, in speaking order |
| `parse_flags` | failed checks (list in `SOURCES.md`) |

`event_votes.jsonl`: `event_id`, `ms_code` (ISO3), `ms_name`, `ms_vote` (`Y`/`N`/`A`/`X`),
`permanent_member`, `source` (`catalogue` / `record`).

`statements.jsonl` (like the GA corpus' `speeches.jsonl`): `statement_id` (`<meeting>#s<seq>`),
`symbol`, `seq`, `date`, `year`, `role` (`speaker` / `presiding` / `national`), `speaker` (as
printed), `affiliation`, `affiliation_source` (`heading`, `cover` when the heading has no country and
the cover page names the speaker, `cover (heading misspelt: …)`, `national statement`), `member`,
`spoke_in`, `collective`, `on_behalf`, `on_behalf_source` (`text` / `index`), `agenda` (last heading),
`first_para`, `last_para`, `n_paragraphs`, `n_chars`, `text` (paragraphs separated by a blank line),
`text_sha256`, `record_sha256`, `provisional`.

`country_names.csv`: `name` (as printed), `ms_code`, `kind` (`state` / `observer` / `organisation` /
`unknown`), `method` (`reviewed` / `manual` / `member_states` / `catalogue` / `unmapped`), `reviewed`
(`yes` / `no`, set by hand), `n_uses`, `example` (a meeting).

`statement_links.jsonl` (the plan's link row): `link_id` (`<event_id>~s<seq>`), `statement_id`,
`event_id`, `meeting`, `date`, `year`, `statement_type` (`before` / `after`), `link_scope` (`single`,
`amendment`, `procedural` for a cluster of one vote; `cluster` when the block covers several),
`cluster`, `cluster_size`, `event_type`, `draft`, `resolution`, `mentions_event` (the speech names
this draft or resolution), `role`, `affiliation`, `ms_code`, `member`, `collective`, `on_behalf`,
`source`, `provisional`, `record_sha256`, `link_method`.

**Scope.** The product and the evaluation cover **draft votes**. Amendment and procedural votes
are parsed as their own events (scaffolding: they separate the roll calls and keep statements about
them off the draft) and reported separately; see the plan, "Amendments and procedural votes", also
for what could be done with them later. `links_review.csv`: `draft_vote` (`yes` = the block is about
a cluster containing a draft vote; these rows come first) and `event_types`.

`statement_positions.jsonl` (Council members' own, non-group statements with a country code):
`link_id`, `statement_id`, `event_id`, `meeting`, `ms_code`, `statement_type`, `link_scope`,
`event_type`, `stated_position` (`Y` / `N` / `A` / `notY` = against or abstained / `conflicting` /
empty), `intended` (future form, before the vote), `cue` (the sentence), `all_cues`, `recorded_vote`,
`consistency` (`consistent` / `differs` / `no position stated` / `ambiguous` = about one of several
amendments, not clear which / `not comparable`).

## Reason model (step 6)

The sentence table, the labelling tools and the classifier are in `reason/`. State, results,
commands and open decisions: `reason/REASON_STATUS.md`. Label rules: `reason/REASON_GUIDELINE.md`.
Claude never reads 2026 (test) text; only Simon labels test, blind.

## Robust parsing

The record's fixed words have small variants ("function" / "functions", "as the President"). We do
not add one rule per variant:

1. Clean the text once when the PDF is read (`paragraphs.clean`).
2. Read the structure first and use few words: the country of a national statement comes from the
   cover page, not from the words.
3. A near-miss check in `count_report.md` lists the President's remarks that a loose search finds and
   the rule missed.
4. `phrase()` writes a wording with its variants in one line (`RULES.md` section 0).

Open ideas: group the President's paragraphs by their first words to find the templates in the data;
list facts that must always be true (a roll call has 15 names); save the 10-record hand check as
regression fixtures; use an LLM as a second reader for stated positions only. Still waiting for
approval: speaker headings typeset in roman (3 of 13,309) and a speaker name that must contain a letter
(1 false turn in S/PV.10201).

## Known limits

- **One sentence splitter** (`splitter.py`), used by `count.py`, `positions.py` and the frozen
  table. Counts differ by scope: `count_report.md` counts sentences after the vote only, the frozen
  table also has the ones before. A change to the splitter rules changes all three, and
  `reason/sentences.py` then stops until a new version is written.

- Links and positions are rule-based and not yet checked by hand (`links_review.csv`,
  `positions_review.md`); the plan's exit criteria are those manual checks.
- Positions: amendments named by ordinal or sponsor ("the third amendment") can't be told apart
  within a cluster; such sentences are marked `ambiguous`, not compared (PECULIARITIES 4.11). A
  sentence about several votes may count for only one.
- A before-block without the President's announcement is taken to be the speakers since the last vote
  or heading, and flagged `before_block_unannounced`.
- After-vote blocks end at the President's next intervention that is not a national statement or a
  "give the floor to the representative of …"; a debate continuing on the same item after the
  explanations of vote may be partly counted. Check `speakers_after`.
- Layout rules were checked on the 2025 and 2026 PDFs only.
