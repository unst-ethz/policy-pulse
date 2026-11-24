# Security Council meeting records: Execution steps 0–6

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
| `reason_data.py` | step 6 classifier data: label file + sentence table → token windows (`[CLS] After the vote. [SEP] s0 [SEP] s1 [SEP] …`, ≤ 512 tokens, half overlap); train and dev only, test unlabelled for `predict` | `reason/sentences_v1.jsonl`, `reason/labels/<file>.jsonl` | |
| `reason_train.py` | step 6 classifier (model A): `zeroshot` NLI baseline, `train` (one run per seed, best epoch by dev AP), `predict` (ids + scores, no text), `report`; needs `uv run --group reason` | `reason_data.py` output, pinned base model from the Hugging Face cache | `reason/runs/<run>/` (`config.json`, `metrics.jsonl`, `dev_predictions.jsonl`), `reason/models/<run>/` |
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

Summary of the state, targets and next steps: `REASON_STATUS.md`. This section and the next are the
detailed log.

The plan's Reason model, steps 1–4. The guideline is `REASON_GUIDELINE.md` (rules, decisions, change
log). Claude never reads 2026 (test) text; only Simon labels test, blind.

```bash
uv run python labelstudio.py convert <export>.json --set check          # Simon's labels → human_check.jsonl
uv run python label_agents.py prompts --set 2025 --frac 0.7 --run 2025-70-v03-sonnet-r1
# main session: one Sonnet subagent per prompt file ("Read <file> and follow it exactly"), as a Workflow
uv run python label_agents.py collect --run 2025-70-v03-sonnet-r1 --annotator subagent-sonnet
# the other 30 %: the same, without the statements the 70 % file already has
uv run python label_agents.py prompts --set 2025 --run 2025-30-v03-sonnet-r1 \
    --exclude agent_2025_2025-70-v03-sonnet-r1.jsonl
uv run python label_agents.py collect --run 2025-30-v03-sonnet-r1 --annotator subagent-sonnet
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
| `labels/agent_2025_2025-30-v03-sonnet-r1.jsonl` | **training labels**: Sonnet subagents, the other 30 % of 2025 | 108 / 1,646 / 398 | 0.3 |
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
  train 190 of 272, dev 59 of 85.
- Run: one Workflow, 50 subagents, no retries, no errors, about 2 minutes, about 2.6M tokens.
- **The other 30 %** (24 Nov 2026, Simon's request, for more training data): run
  `2025-30-v03-sonnet-r1`, same method. `--exclude` leaves out the 249 statements of the 70 % file
  (overlap 0); the instructions and guideline part of the prompts is byte for byte the same as in the
  70 % run (same SHA-256). One Workflow, 22 subagents, no retries, no errors, about 1 minute, about
  1.1M tokens. Result: train 82 statements (1,288 sentences, 304 Reason), dev 26 (358, 94); Reason
  rate 24 % (70 % run: 21 %), median 3 per statement, 11 statements without a reason. Maximum 23
  (S/PV.10009#s7, China on Haiti, 48 sentences with three numbered objections: correct by the
  guideline). Hard is ticked on 102 of 108. With both files all 357 statements of 2025 are labelled:
  train 272 (4,465 sentences, 945 Reason), dev 85 (1,312, 304).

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
| **Simon vs Opus subagents, check 2 (blind, v0.3)** | **0.56** | 185 |
| **Simon vs Sonnet subagents, check 2** | **0.59** | 185 |
| Simon vs Haiku subagents, check 2 | 0.46 | 185 |
| **Simon vs Sonnet 70 % run (the training labels), check 2** | **0.52** | 185 |

- **Contamination:** the 10 statements in the section 4 answers table are in every prompt, so
  agreement on them is no test. Only the other 10 check statements and check 2 measure the labels.
- 0.53 is below the 0.6 target, on a small sample, against v0.2 labels. Sonnet labels more
  "today's vote reflects our commitment …" and "the resolution is a constructive step" sentences;
  Simon labels more condemnation and background sentences (e.g. S/PV.9958#s3:4, 7; S/PV.10001#s11:4,
  6).
- **Hard / unsure** is ticked on 232 of 249 statements (93 %): no signal. A stricter definition is
  needed before it can pick statements for review.
- Reason per statement: median 3, 90 % at most 7, maximum 18 (the guideline expects 0–5).

**Check 2, Simon blind (24 Nov 2026):** the Label Studio export
`labelstudio/exports/project-2-at-2026-11-24-12-53-c6ba5b11.json` → `labelstudio.py convert …
--set check2` → `labels/human_check2.jsonl` (10 statements, 185 sentences, 20 Reason; no
problems). The first clean test of v0.3:

| Against Simon | Kappa | Precision | Recall | Reason | Same key | Their key in Simon's Reason |
|---|---|---|---|---|---|---|
| Opus (check 2 run) | 0.56 | 0.52 | 0.75 | 29 | 6 of 6 | 7 of 9 |
| Sonnet (check 2 run) | 0.59 | 0.56 | 0.75 | 27 | 4 of 6 | 5 of 9 |
| Haiku (check 2 run) | 0.46 | 0.42 | 0.75 | 36 | 5 of 6 | 6 of 9 |
| Sonnet 70 % run (training labels) | 0.52 | 0.50 | 0.70 | 28 | 4 of 6 | 6 of 9 |

- Still below the 0.6 target, about the same as check 1 (0.53). The models find Simon's reasons
  (recall 0.7–0.75) but mark about 40 % more sentences: precision against Simon is about 0.5.
- Types of disagreement (sentence ids in `human_check2.jsonl`):
  - The models also mark the sentences next to the reason that restate or judge it:
    S/PV.10006#s17:9–10 ("We regret that this is not the case"; "seemed to do little else than
    divide"), S/PV.10001#s23:5–6 ("It is also the reason we voted against …").
  - Situation description before the reason: S/PV.9860#s4:7–8 (Sonnet only).
  - Pride or solidarity framing: S/PV.10009#s5:0, 29 ("proud to support … to answer the call").
  - Simon marks features of the text that the models leave out: S/PV.10009#s5:17, 26.
  - Misses: the training labels have no reason in S/PV.10030#s11 (Simon and Opus: 1–3); Simon has
    none in S/PV.10001#s13 (all models: 2).
- Opus is not clearly better than Sonnet against Simon (0.56 against 0.59), so a change of teacher
  does not fix this. The difference is mostly where a reason stops, which the guideline must decide.
- The 10 check 2 statements are in the training data (the sample always takes them), so check 2
  cannot test model A.

**Guideline v0.4 (24 Nov 2026), tried on check 2, not adopted yet.** Simon's decisions on the
types above are in `REASON_GUIDELINE.md` section 3 as text and in its change log; no check 2 sentence
is in sections 1–4 (checked in the prompt). Sonnet, run `check2-v04-sonnet-r1`:

| Against Simon | Raw kappa | Raw precision | Raw recall | Adjudicated kappa | Reason |
|---|---|---|---|---|---|
| Sonnet v0.3 (check 2 run) | 0.59 | 0.56 | 0.75 | 0.65 | 27 |
| Sonnet v0.3 (training labels) | 0.52 | 0.50 | 0.70 | 0.58 | 28 |
| Opus v0.3 | 0.56 | 0.52 | 0.75 | 0.61 | 29 |
| Sonnet v0.4 | 0.56 | 0.47 | 0.90 | 0.61 | 38 |

"Adjudicated" = Simon's labels with his type 1 decision applied (S/PV.10006#s17:9–10 Reason).
v0.4 fixes the two errors it was written for (S/PV.9860#s4 now exactly 5, 6, 9; S/PV.10030#s11 now
1–3), but the rule "why the mission or measure that the draft renews or creates is needed or good"
makes Sonnet label much more in supportive statements (S/PV.10009#s5: 12 sentences, Simon 3;
S/PV.9880#s4: 6, Simon 2; S/PV.10001#s13: 3, Simon none). Net: no gain. One run each; Sonnet run to
run is kappa 0.85, so ±0.05 is noise. Check 2 is now tuning data, not a clean test: a further
guideline version needs new statements to measure it. The training labels stay v0.3.

**In git:** `data/` is gitignored. The files above (not `agent_runs/*/out/` or the prompt files, which
the label rows and the manifests replace, and not the PDFs or other tables) were added with
`git add -f`. After a change, `git add -u` picks them up; a new file needs `-f` again.

## Reason classifier (step 6, model A)

```bash
uv sync --group reason        # once: torch (CUDA 12.6 wheels on Linux/Windows), transformers, …
cd notebooks/Simon/sc
uv run --group reason python reason_train.py zeroshot                           # NLI baseline on dev
uv run --group reason python reason_train.py train --name A25-e20 --epochs 20 --seeds 1 2 3
uv run --group reason python reason_train.py report                             # table of all runs
uv run --group reason python reason_train.py predict --run A25-e20-s3 --split dev # ids + scores only
```

`uv sync` without `--group reason` removes the group again (also `--group notebooks`; both can be
given). The Docker image does not install it. One epoch takes about 28 s on the RTX 3070 Ti laptop
GPU (8 GB, bf16); a 20-epoch run about 10 min.

**Setup** (approved 24 Nov 2026, as proposed in the plan, Reason model step 5):
- Base model `MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c`, commit `eff31bcd…`, from the
  Hugging Face cache (not in git). The NLI head is dropped; a new linear head reads the `[SEP]` after
  each sentence.
- Input `[CLS] After the vote. [SEP] s0 [SEP] s1 [SEP] …` (only before/after the vote). Windows of
  whole sentences, ≤ 512 tokens, the next window starts halfway into the previous one; a sentence
  in two windows gets the mean logit. 2025: longest sentence 165 tokens; 35 % of statements need
  more than one window; train 190 statements → 295 windows, dev 59 → 93.
- Labels: `agent_2025_2025-70-v03-sonnet-r1.jsonl` (train 3,177 sentences, 641 Reason; dev 954,
  210 Reason). BCE with `pos_weight` = 3.96. AdamW (encoder 2e-5, head 1e-4, weight decay 0.01),
  10 % warmup then linear decay, batch 4 × 2, bf16, gradient clipping 1.0, head dropout 0.1.
- Best epoch by dev average precision. Each run writes `runs/<run>/config.json` (all args, model and
  commit, SHA-256 of the label file and the sentence table, git commit, versions), `metrics.jsonl`
  (one row per epoch) and `dev_predictions.jsonl` (no text; `threshold: null`). Models:
  `models/<run>/` (encoder + tokenizer as safetensors, `head.pt`), 710 MB each.

**Results on dev (24 Nov 2026), best epoch, mean ± sd over 3 seeds:**

| Run | AP | ROC-AUC | P@0.5 | R@0.5 | F1@0.5 | kappa@0.5 | P@1 | Key@1 |
|---|---|---|---|---|---|---|---|---|
| `zeroshot-nli` (no training) | 0.247 | 0.488 | 0.206 | 0.500 | 0.292 | −0.029 | 0.291 | 0.145 |
| `A` (10 epochs, plan) | 0.398 ± 0.037 | 0.731 ± 0.031 | 0.368 | 0.651 | 0.469 | 0.262 ± 0.043 | 0.503 | 0.242 |
| **`A-e20`** (20 epochs) | **0.591 ± 0.039** | **0.831 ± 0.016** | 0.548 | 0.654 | 0.596 ± 0.007 | **0.468 ± 0.010** | 0.733 | 0.418 |

Base rate on dev: 22 % Reason. AP = average precision; P@1 = in statements with a Reason, the top
sentence is a Reason; Key@1 = the top sentence is the Key.

- **Zero-shot is at chance.** Hypothesis "The speaker gives a reason for how their country voted."
  (premise: header + sentence). Two other wordings were tried once and not kept: AP 0.31 and 0.26.
  The NLI head ranks a clear made-up example correctly but gives it only 0.10 entailment.
- **10 epochs were too few:** in all 3 seeds the last epoch was the best and the loss still fell.
  With 20 epochs the curves are flat from about epoch 15 (best epochs 20, 16, 16). So 20 epochs is
  now the default for model A. This choice was made on dev, so dev is a little optimistic; test
  is not touched.
- **Meaning:** dev labels are Sonnet's, so this is agreement with the teacher (kappa 0.47), not
  with truth. For comparison: Sonnet vs Opus on check 2 kappa 0.87, Sonnet vs Simon 0.53. The
  model is far from the target (lower bound of precision ≥ 95 % at a threshold) and has only
  ~640 positive training sentences. `none_correct` (statements without a Reason where no sentence
  passes 0.5) uses only 4 dev statements, so it means little.
- Nothing has been run on test (2026). `predict --split test` writes ids and scores, no text.

**All of 2025 (`A25-e20`, 24 Nov 2026, Simon's request "retrain on the v0.3 data").** `--labels`
now takes several files; the default is both v0.3 Sonnet files (70 % + 30 %), and a statement in two
files is an error. Train 272 statements (414 windows, 4,465 sentences, 945 Reason), dev 85 (126
windows, 1,312 sentences, 304 Reason), `pos_weight` 3.72, same settings as `A-e20`, about 39 s per
epoch. The dev set grew, so the old runs were scored again on the same statements
(`predict --split dev` for every seed, then `metrics` on each subset; mean ± sd over 3 seeds):

| Dev statements | Run | AP | ROC-AUC | F1@0.5 | kappa@0.5 | P@1 | Key@1 |
|---|---|---|---|---|---|---|---|
| all 85 | `A-e20` (190 train) | 0.586 ± 0.061 | 0.822 ± 0.029 | 0.594 | 0.457 ± 0.034 | 0.749 | 0.399 |
| all 85 | **`A25-e20` (272 train)** | **0.680 ± 0.038** | **0.862 ± 0.007** | **0.643** | **0.525 ± 0.039** | **0.827** | **0.440** |
| old 59 | `A-e20` | 0.591 ± 0.040 | 0.831 ± 0.016 | 0.596 | 0.468 ± 0.010 | 0.739 | 0.418 |
| old 59 | `A25-e20` | 0.677 ± 0.041 | 0.864 ± 0.010 | 0.641 | 0.531 ± 0.036 | 0.806 | 0.442 |

- **More data helps:** +43 % training statements gives +0.09 AP on the same dev statements, more
  than the seed spread. The curve is still going up, so more labels (2024) will likely help again.
- **Best epoch is now 10–12** (seeds: 10, 10, 12): an epoch has more steps (52 instead of 37), and
  after epoch 10 the training loss falls to about 0.02 while dev AP stays flat (overfitting). Next
  runs can use `--epochs 12`; 20 does no harm, because the best epoch is kept.
- Still agreement with the Sonnet teacher; on check 2 the teacher agrees with Simon at kappa 0.52.

**Prototype:** `app/pages/sc_statements_page.py` shows the `predict` output of `A25-e20-s3` (the
best dev seed, AP 0.72; `SC_REASON_RUN` selects another run) for S/PV.10046 (dev):
`uv run --group reason python reason_train.py predict --run A25-e20-s3 --split dev` writes
`runs/A25-e20-s3/predictions_dev.jsonl`, which the page reads (plan, "UI prototype").

**Next (not started):** more training labels (2024: fetch and parse, sentence table v2, Sonnet),
model B/C, calibration and threshold (plan step 6), error analysis on dev. The `A-s*` and `A-e20-s*`
models (710 MB each) can be deleted when they are no longer compared.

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
