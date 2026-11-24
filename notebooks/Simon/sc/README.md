# Security Council meeting records: Execution steps 0–5

Scripts for Execution steps 0–5 of `../vote_rationale_decisions.md`, run on the Council's years
80–81 (2025–26): collect the verbatim meeting records (`S/PV`) and the catalogue's structured data on
them (0), find every vote event and count the statements around it (1), cut out every statement
(2), link statements to votes (3), map country names to ISO3 (4), and read the position a
delegation states about its vote, checked against its recorded vote (5).

**`RULES.md` is the central list of the rules used to read a record: the fixed words that find
votes, outcomes (adopted / failed / vetoed), before/after blocks and stated positions, and the
Charter rules behind them. `SOURCES.md` says which field comes from the catalogue and which from the PDF, and how the two are
checked against each other. `PECULIARITIES.md` lists every quirk of the sources and how the code
handles it. `GLOSSARY.md` explains the terms. `REASON_GUIDELINE.md` is the labelling guideline for
the reason model (step 6).** File layout follows the GA 79 corpus (`../ga79_meeting_records_corpus.md`);
vote tables use the column names of the library's SC voting dataset
(`notebooks/data/SC/2025_07_21_sc_voting_md.md`) and the app's `resolution_outcomes` / `resolution_votes`.

## Scripts

| Script | Does | Reads | Writes |
|---|---|---|---|
| `fetch.py` | step 0: list meetings in the catalogue, download PDFs | catalogue, documents.un.org | `meetings.jsonl`, `pdf/` |
| `catalog.py` | drafts, voting data, speech index from the catalogue | catalogue | `catalog_*.jsonl`, `catalog/raw/` (cache) |
| `paragraphs.py` | PDF → paragraphs | `pdf/` | `meeting_records.jsonl`, `meeting_paragraphs.jsonl` |
| `record.py` | (module) what only the PDF tells: composition, statements, vote order, roll calls, before/after blocks | paragraphs | — |
| `count.py` | step 1: merge record + catalogue, check, count | all of the above | `vote_events.jsonl`, `event_votes.jsonl`, `count_report.md` |
| `statements.py` | step 2: every statement, with speaker, country, language, group | paragraphs, speech index | `statements.jsonl` |
| `countries.py` | step 4: names as printed → ISO3, for review (+ shared name helpers) | statements, roll calls, member_states, catalogue | `country_names.csv` |
| `links.py` | step 3: statement → vote event, before/after, scope | records, `vote_events`, `statements`, `country_names.csv` | `statement_links.jsonl`, `links_review.csv` |
| `positions.py` | step 5: stated position by rules vs the recorded vote | `statement_links`, `statements`, `event_votes` | `statement_positions.jsonl`, `positions_review.md` |
| `sentences.py` | step 6 prep: **frozen, versioned** sentence table + train/dev/test split for the reason model; never overwrites a version | `statement_links`, `statements` | `reason/sentences_v<N>.jsonl` (+ `.manifest.json`, `.sample.md`) |
| `labelstudio.py` | step 6 labelling: Label Studio config + task files (`check`: 20 train statements; `test`: 50 statements of 2026, S/PV.10119 first, blind), written once; `convert` turns a Label Studio JSON export into label rows | `reason/sentences_v1.jsonl`, `REASON_GUIDELINE.md` | `reason/labelstudio/` (`config.xml`, `*_tasks.json` + manifests), `reason/labels/human_<set>.jsonl` |
| `label_agents.py` | step 6 pre-labels: prompt files for Claude Code subagents (instructions + guideline sections 1–4 + a batch of statements, shown as in Label Studio), then `collect` validates their JSON and writes label rows in the `convert` format; sets `check`, `check2`, `train`, `dev`, `2025`, never `test`; `--frac` for a seeded sample | `reason/sentences_v1.jsonl`, `reason/labelstudio/*_tasks.json`, `REASON_GUIDELINE.md` | `reason/labels/agent_runs/<run>/` (prompts, `manifest.json`, `out/`), `reason/labels/agent_<set>_<run>.jsonl` |
| `common.py` | paths, symbol helpers, HTTP + catalogue search | | |
| `flowchart.py` | draws the sources flowchart (no dependencies) | | `sources_flowchart.svg` |

## Run

From this folder (`pymupdf` is pulled in ad hoc; not yet in `pyproject.toml`):

```bash
uv run --with pymupdf python fetch.py --subset test   # Feb 2025 + Jan 2026 (39 records)
uv run python catalog.py                              # years 80 81, cached
uv run --with pymupdf python paragraphs.py
uv run python count.py                                # step 1, offline from here on
uv run python statements.py                           # step 2
uv run python countries.py                            # step 4 (needs statements + roll calls)
uv run python links.py                                # step 3 (needs country codes)
uv run python positions.py                            # step 5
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

## Reason labels (step 6)

The plan's Reason model, steps 1–4. The guideline is `REASON_GUIDELINE.md` (rules, decisions, change
log). Claude never reads 2026 (test) text; only Simon labels test, blind.

```bash
uv run python labelstudio.py convert <export>.json --set check          # Simon's labels → human_check.jsonl
uv run python label_agents.py prompts --set 2025 --frac 0.7 --run 2025-70-v03-sonnet-r1
# main session: one Sonnet subagent per prompt file ("Read <file> and follow it exactly"), as a Workflow
uv run python label_agents.py collect --run 2025-70-v03-sonnet-r1 --annotator subagent-sonnet
```

**Files in `reason/` (in git, see below):**

| File | What | Statements / sentences / Reason | Guideline |
|---|---|---|---|
| `sentences_v1.jsonl` (+ manifest) | frozen sentence table, train/dev/test split | 613 / 9,842 / – | |
| `labelstudio/config.xml`, `*_tasks.json` (+ manifests) | Label Studio config and tasks: `check` (20 train), `check2` (10 new train), `test` (50 of 2026, S/PV.10119 first) | | |
| `labelstudio/exports/check_from_db_20261124.json` | Simon's `check` annotations, the source of `human_check.jsonl` | 20 | |
| `labels/human_check.jsonl` | Simon, guideline check 1 | 20 / 345 / 64 | 0.2 |
| `labels/claude_check.jsonl` | Claude (main session, Opus), guideline check 1 | 20 / 345 / 75 | 0.2 |
| `labels/agent_check2_check2-v03-r1.jsonl` | Opus subagents, check 2 | 10 / 185 / 29 | 0.3 |
| `labels/agent_check2_check2-v03-sonnet-r1.jsonl` | Sonnet subagents, check 2 | 10 / 185 / 27 | 0.3 |
| `labels/agent_check2_check2-v03-haiku-r1.jsonl` | Haiku subagents, check 2 | 10 / 185 / 36 | 0.3 |
| `labels/agent_2025_2025-70-v03-sonnet-r1.jsonl` | **training labels**: Sonnet subagents, 70 % of 2025 | 249 / 4,131 / 851 | 0.3 |
| `labels/agent_runs/<run>/manifest.json` | per run: set, guideline, sample fraction and seed, batches with statement ids and prompt SHA-256 | | |

Every label row has `sentence_id`, `statement_id`, `k`, `set` (`train`/`dev`/`check`/`check2`),
`label` (Reason or Key reason = 1), `key`, `statement_no_reason`, `statement_hard`, `note`,
`annotator`, `source` (`human` / `llm` / `llm-subagent`), `guideline`, `sentences_version`,
`labelled_at`; agent rows also `why`, `run`, `prompt_sha256`. Join to the text by `sentence_id`.

**How the agent labels were made (decisions of 24 Nov 2026):**

- Claude Code subagents, not the API (no key needed). Each subagent gets one prompt file and nothing
  else: the instructions, guideline sections 1–4 and 5 statements shown as in Label Studio (header
  and numbered sentences, no vote, no draft text). It writes one JSON file per statement.
- Model: **Sonnet** for the bulk run. On check 2, Opus and Sonnet agree at kappa 0.87, Haiku is
  further off (0.71–0.72), so Sonnet is the cheaper teacher at about Opus quality.
- Sample: `--frac 0.7` takes `round(0.7 × n)` statements per split with seed `SEED + 3` (20261126);
  the 30 check and check2 statements are always in (their human labels allow a comparison). Result:
  train 190 of 272, dev 59 of 85. The other 30 % of 2025 is not labelled yet (reserve for active
  learning or more training data).
- Run: one Workflow, 50 subagents, no retries, no errors, about 2 minutes, about 2.6M tokens.

**Results:**

| Comparison | Kappa | Sentences |
|---|---|---|
| Simon vs Claude, check 1 (v0.2) | 0.40 | 345 → led to v0.3 |
| Opus vs Sonnet subagents, check 2 | 0.87 | 185 |
| Sonnet 70 % run vs Sonnet check-2 run (same statements) | 0.85 | 185 |
| Sonnet 70 % run vs Claude, check 1 | 0.79 | 345 |
| Sonnet 70 % run vs Simon, check 1, his v0.2 labels as they are | 0.48 | 345 |
| same, with the v0.3 answers (guideline section 4) applied, 10 statements in that table | 0.97 | 217 (contaminated) |
| same, **10 statements not in that table** | **0.53** | 128 |

- **Contamination:** the 10 statements in the section 4 answers table are in every prompt, so
  agreement on them is no test. Only the other 10 check statements and check 2 measure the labels.
- 0.53 is below the 0.6 target, on a small sample, against v0.2 labels. Sonnet labels more
  "today's vote reflects our commitment …" and "the resolution is a constructive step" sentences;
  Simon labels more condemnation and background sentences (e.g. S/PV.9958#s3:4, 7; S/PV.10001#s11:4,
  6).
- **Hard / unsure** is ticked on 232 of 249 statements (93 %): no signal. A stricter definition is
  needed before it can pick statements for review.
- Reason per statement: median 3, 90 % at most 7, maximum 18 (the guideline expects 0–5).

**Open:** Simon labels check 2 blind (Label Studio project 2, import `check2_tasks.json`; he does not
see the model labels before). That is the first clean test of v0.3. Then Simon labels `test`.

**In git:** `data/` is gitignored. The files above (not `agent_runs/*/out/` or the prompt files, which
the label rows and the manifests replace, and not the PDFs or other tables) were added with
`git add -f`. After a change, `git add -u` picks them up; a new file needs `-f` again.

## Robust parsing

The record's fixed words have small variants ("function" / "functions", "as the President",
"Minister for Foreign Affairs" instead of "representative of"). We don't add one rule per variant.

Done (Nov 2026):

1. **Clean the text once** when the PDF is read (`paragraphs.clean`): no soft hyphens or
   zero-width characters; one kind of hyphen and space.
2. **Structure first, few words**: the President's national statement opens on "statement in my
   (national) capacity"; the country comes from the cover page, not from the words.
3. **Near-miss check** in `count_report.md`: a loose search beside each fixed wording of the
   President lists what the rule missed. First run: 98 hits; after fixing the rules and limiting it
   to the President's own remarks, 1 (a harmless split paragraph, PECULIARITIES 3.17).
4. **`phrase()`** writes a wording with its variants in one line (`RULES.md` section 0).

Effect: 64 more national statements (269 → 333), 15 more links (754 → 769). S/PV.10130 (the
vetoed Strait of Hormuz draft) now has its 13 explanations of vote; year-81 pool 233 → 246
statements. No link was lost (compared with the previous run).

Next, not done yet:

5. **Find the templates in the data**: group the President's paragraphs by their first 5–6 words,
   count, and read the top ~50 once. Confirms the rule list from the data, not from memory. Most
   useful for the GA track, where the wording varies more.
6. **Facts that must always be true** (listed in the report, not stopping the run): no `speaker` or
   `national` statement contains "I give the floor" or "The meeting rose"; each national statement
   ends with a resume line or the end of the President's turn; the President's country, when in the
   speech index for a meeting, has a national statement; a roll call has 15 names.
7. **Regression fixtures**: the 10-record hand check (step 2) saved as expected cuts and links;
   each change must keep them.
8. **An LLM as a second reader for stated positions only**: label the ~700 member links once, review
   where it and the rules disagree. Finds the ~10 % the rules miss ("pleased to vote", "will
   therefore vote"). Cutting and linking stay rule-based (in scope, must be exact and transparent).

Still waiting for approval: speaker headings typeset in roman (3 of 13,309: S/PV.10056, 10057,
10060; none at a vote meeting) and a speaker name that must contain a letter (1 false turn "(" in
S/PV.10201).

## Known limits

- **One sentence splitter** (`sentences.sentence_texts`), used by `count.py`, `positions.py` and
  the frozen table. Until Nov 2026 `count.py` and `positions.py` had a simple regex that also split
  after "Mr."; the switch left links and positions unchanged and removed the speaker prefix from
  141 cue sentences (history and numbers in the `sentences.py` docstring). Counts still differ by
  scope: `count_report.md` has 3,881 sentences after the vote in 2026; `reason/sentences_v1.jsonl`
  has 4,065, because it also has the 184 before the vote. A change to the splitter rules changes
  all three, and `sentences.py` then stops until a new version is written.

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
