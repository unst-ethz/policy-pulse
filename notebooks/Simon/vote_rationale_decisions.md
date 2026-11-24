# Vote rationale: decisions and execution

*Nov 2026. **The current plan**, meant to be read on its own. It folds in the review in
`research_brief_sc_vote_explanations.md` (marked "brief" below; its numbered sources back each point)
and everything from the earlier GA-first design (`legacy/vote_rationale_approach.md`) that still applies.
It replaces the earlier "GA session 79 plenary" first milestone. SC sources and download code:
`sc_meeting_records.md`. GA data: `ga79_meeting_records_corpus.md`. Model choice and training of the
reason model: `reason_model_research.md` (marked "research" below; it also keeps the model plan as it
was before the research, section 0).*

## What we show, and what we never show

The tool cannot show *motivation*. It can show, reliably, **what a delegation said on the record about
its vote**.

| Level | Example | Evidence | In the tool? |
|---|---|---|---|
| Vote | "Voted No" | voting record | already there |
| Statement exists | "Made a statement after the voting (S/PV.9866)" | link from the record's structure | **yes** |
| Stated position | "Said it abstained" | rule match, checked against the roll call | **no**: an internal check of the pipeline and a help for the reason step; it repeats the vote. Only a reviewed `differs` (e.g. "our vote should have been recorded as …") may be shown, as a note |
| Stated reason | the delegation's own sentence(s), highlighted in the full statement | sentence classifier, ≥95 % precision | **yes** |
| Reason category | chip: *legal / humanitarian / drafting …* | validated classifier | later, only if validated |
| Paraphrase | "Objected that the text prejudges talks" | generated text | **no** |
| Inferred preference | ideal point, bloc alignment | statistical model | stays in the existing alignment views, never labelled as a reason |
| Motive / cause | "voted No because of aid" | causal design | **no** |

- Wording everywhere (UI, table and field names): "statement", "explanation of vote", "stated reason".
  Never "why", "motive" or "because".
- One info tooltip: *public statements are diplomatic acts and may not reflect all considerations behind
  a vote.*
- The feature must still be useful if every model output is thrown away: the statement link and the
  full text alone are the base layer.

## Choices made

| # | Choice | Why |
|---|---|---|
| 1 | Show **what a delegation said on the record about its vote**: its own words, with a link to the record. No motives, no generated text. **Scope: votes on draft resolutions** (adopted, failed or vetoed); amendment and procedural votes are parsed but not shown or evaluated (see "Amendments and procedural votes"). | We can verify it, so the app can't put words in a delegation's mouth. The resolution is what readers look up. |
| 2 | **Security Council first**: years 80–81 (2025–26). The GA follows as a second track (Janic: sessions 80/81 via transcripts; see "GA second track"). | SC records are verbatim, the explanations sit in the same meeting as the vote, the 15 members mostly speak, and the volume is small enough to check every link by hand. |
| 3 | **Source:** the official record (`S/PV`) from documents.un.org. transcripts.un.org (`sc/{meeting no}`) only as a labelled stopgap, replaced once the record appears. Records are **versioned** (see "Provenance"). | The official record arrives about 2 weeks after the meeting, first marked "Provisional", and can still be corrected or reissued afterwards (SC rules 49–52; brief). The transcript is unofficial speech recognition. |
| 4 | **Votes: catalogue first, record for the rest.** What was voted on, sponsors, outcome and resolution come from the library catalogue's draft records (MARC type B02); country votes from its voting data (B23) where it exists. The record supplies the order of the votes and the roll calls the catalogue lacks; where both have a roll call they are compared country by country. | Checked Nov 2026 (`sc/ingest/SOURCES.md`): the catalogue has every draft and amendment put to a vote, but voting data only for adopted resolutions and some failed drafts (catalogued later as "work in progress"). Amendments, procedural motions and most failed or vetoed drafts, often the most contested votes, have roll calls only in the record. |
| 5 | **Linking by the record's structure, no search.** Each record is parsed as an **ordered list of vote events**, anchored on the printed roll calls: procedural motion → vote, amendment → vote, draft → vote → outcome. Each event is matched to its catalogue draft by symbol and meeting. Statements attach to the event whose "before/after the voting" block they sit in. | The President announces each draft symbol ("I shall put to the vote the draft resolution contained in document S/YYYY/NNN"), so the link is exact. But one meeting can hold several votes (brief: S/PV.9866 has an adjournment motion and amendments, each with a roll call, before S/2025/112 → resolution 2774; some 2026 meetings vote on several separate drafts). A mention of "the resolution" nearby is not enough. The catalogue links a draft to its meeting but not to a position within it, and the speech index has no order and no before/after, so the record stays the only source for this. |
| 6 | **Stated position by rules** ("we abstained", "voted against", "we will abstain"), checked against the recorded vote of *that event*. Every mismatch is reviewed. Not shown in the app (see the table above): a check, not data. | Cheap and transparent; mismatches show up parser and linking bugs. The reason model doesn't have to work out the vote. |
| 7 | **Reasons = choosing whole sentences, not writing them.** A **binary** classifier: does this sentence state a reason for the delegation's vote? The whole original sentence is shown, never a clipped span. The model sees the sentence in its statement (the whole statement or its neighbours, to test), **never the vote**. "No explicit reason" is a valid answer. | Position comes from the rules (6), so the model only needs one label. Whole sentences match the product ("the delegation's exact words") and avoid an extra editorial cut. Hiding the vote stops the model from learning vote-specific shortcuts or inventing reasons that fit it (brief). |
| 8 | **Definition of a reason:** a sentence is positive only if it *explicitly* gives a reason linked to the delegation's own vote on the linked draft. Policy positions, praise for the sponsors, descriptions of the text or accusations count only when the text ties them to the vote. *Guideline v0.2 (Nov 2026): labelled by intuition with examples; a sentence that only names the vote ("For those reasons, we abstained") is negative, the sentences it points to are positive; a reason with no linking word is labelled by intuition and flagged `adjacent`, to decide after the guideline check.* | Narrower than generic "argument/premise" labels from argument-mining corpora, which don't require a link to one specific vote (brief). Humans have to agree on it before any model can (see Reason model, step 1). |
| 9 | **Reason model:** a rules baseline, then a small fine-tuned encoder running locally that **reads the whole statement and gives a score to each sentence**. Primary: **DeBERTa-v3-base (~183M) started from an NLI checkpoint** (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c`, or Political DEBATE base). Main alternative: ModernBERT-base (~149M). An LLM is used only as a teacher, to pre-label training data. **We take the cheapest model that meets the target.** Pretraining, larger and smaller models stay open (see "Open avenues"). | Runs locally, gives the same output every time, costs almost nothing. The NLI start helps most with ≤1,000 labels and rare positives (research: Laurer et al. 2024). A statement has ~16 sentences, close to DeBERTa's 512-token limit; ModernBERT reads it in one pass. No small model is needed for speed: ~4,000 sentences a year run on CPU in minutes. The human-labelled test set decides, not the LLM. |
| 10 | **Publishing rule:** pick the threshold on a calibration split with a **binomial bound** (corrected for testing several thresholds), so that the **lower 95 % confidence bound** of precision on the test set is ≥95 %. Temperature scaling on dev makes the scores readable as probabilities. Below the threshold, show no reason. | ≥95 % is a promise about what gets published, so it needs a bound, not a point estimate: a threshold set from observed precision missed its target in more than half of the splits (research: Geifman & El-Yaniv 2017). Temperature scaling doesn't change the order of the scores, so it can't raise precision; raw scores are still miscalibrated (Guo et al. 2017). |
| 11 | **Validation:** a 100 % manual check for SC 80–81, on links to draft votes (scope, see 1). Targets: country ≥99 %, vote link ≥97 %, stated position ≥97 %, reason sentences ≥95 % precision (lower bound, see 10). | The volume allows checking everything, and getting the country wrong is the worst possible error. |
| 12 | **No leaks between training and test:** split by meeting (all sentences of a meeting in one part) and by time: train on early 2025, dev on late 2025, test on 2026. Also try leaving whole delegations out. The test set is human-labelled and is not built with the rules. | Delegations repeat formulas across meetings; random sentence splits would reward memorising them (brief: Elangovan et al.). If precision collapses for unseen delegations, the model learned their phrasing, not what a reason is. |
| 13 | **Integration:** an offline pipeline writes Postgres tables and logs a successful row in `ingestion_runs`. The app only reads, with no API and no LLM at request time. | Same pattern as the existing vote data; without the `ingestion_runs` row the app never reloads the new tables (see Integration). |
| 14 | **Labels in the UI:** interpreted speech ("spoke in …"), provisional record, transcript, group statement, non-member speaker; for the GA also "Secretariat summary". | Readers must know what kind of text they are looking at. |
| 15 | **Not now:** reason categories, per-country patterns, summaries, SC→GA generalisation, span output (only as an experiment, see Reason model), amendment and procedural votes as content (see "Amendments and procedural votes"). | Only after validation. |

## Linking: how a record is read

1. **Speaker turns:** bold speaker names open a turn (same layout as GA records); presiding-officer
   turns and italic narration (vote results, "was adopted as resolution …") are kept separate.
2. **Vote events:** every procedural motion, amendment and draft gets its own event with its symbol,
   type, recorded vote (in favour / against / abstaining lists) and outcome (adopted / failed / vetoed).
   Amendments are voted in a fixed order before the draft (SC rule 36; brief).
3. **Statement blocks:** "statements before the voting" attach to the event(s) that follow, and
   "statements after the voting" to the event(s) just voted. If a block covers several drafts and a speech
   doesn't say which one it means, keep it linked to all of them with `link_scope = "cluster"` and say so
   in the UI.
4. **Before vs after the vote:** after-vote statements are the clear case. Before-vote statements
   often announce the intended vote ("we will abstain") but also contain advocacy, negotiating positions
   and conditions; the position rules must tell these apart. Leaving them out is simpler but loses
   recall (brief, see Open questions).
5. **Who counts:** only the Council members' own turns are explanations of vote. Invited non-members
   (rules 37/39) are kept but flagged, since they have no vote. The President speaking "in my capacity as the
   representative of …" is speaking for their own country; this has to be detected (check how the records
   phrase it).
6. **Countries:** names as printed → the app's ISO3 codes through a closed, fully reviewed table.
   For Council members the catalogue's voting data already gives ISO3 codes (field 967), which
   `sc/ingest/count.py` uses; the reviewed table is still needed for non-member speakers. Seed it from
   `member_states` (multilingual names). Unmapped names are left out and logged.
7. **Group statements** ("on behalf of …"): flag as `collective`, store the group name, and **don't**
   copy them onto the members (membership changes over time and members sometimes vote differently).
   The catalogue's speech index files these under the group (`on_behalf` in
   `catalog_speeches.jsonl`, e.g. "Group of Arab States" for Kuwait), a ready second source for the flag.

**One row per link:** country, vote event (id, type, draft symbol, resolution symbol if adopted), meeting
symbol, turn number, paragraph range, `statement_type` (before / after the vote), `link_scope` (single /
cluster / amendment / procedural / unclear), `collective`, `spoke_in`, source (record / transcript),
provisional flag, record version/hash, `link_method`, stated position, consistency with the recorded vote
(`consistent / differs / not comparable`).

## Amendments and procedural votes

**What we do now (Nov 2026).** They are parsed as their own vote events but are **scaffolding**,
not content:
- An amendment is a separate vote before the vote on the draft. An adopted amendment changes the
  text, and the Council then votes on the draft as amended, so a member can vote differently on
  the two. A procedural vote (adopting the agenda, adjourning) is about how the Council works,
  not a text.
- They are kept apart because the record prints them back to back in one cluster, followed by one
  block of explanations. Without separate events, their roll calls and outcomes would be read as
  the draft's, and sentences about an amendment ("we voted for the third amendment") would count
  as a position on the resolution (`sc/ingest/PECULIARITIES.md` 4.11).
- The app shows and the plan evaluates only links to draft votes. `positions_review.md`,
  `count_report.md` and `links_review.csv` report draft votes first and the rest separately.
- 2025–26: 5 amendments (all at S/PV.9866: 3 failed, 2 vetoed), 9 procedural votes (6 of them
  agenda votes forced in 2026), 76 drafts.

**What we could do with them later** (not planned; each needs its own check):
- **Context on the resolution card:** "before the vote, an amendment by X on Y failed (votes …)",
  and a member's vote on it next to its vote on the resolution. It shows where a text was
  contested.
- **Reasons that point to an amendment:** "we abstained because our amendment was rejected" is a
  reason for the resolution vote that only makes sense next to the amendment vote. A possible
  reason category (choice 15).
- **Positions on amendments:** resolve "the third amendment presented by …" with the catalogue's
  sponsors and the order of the votes (rejected for now as fragile: one case in two years,
  `sc/ingest/PECULIARITIES.md` 4.11).
- **A dataset the library lacks:** the catalogue has no voting data for amendments or procedural
  votes; our roll calls fill that gap and could be shared or offered back.
- **Agenda votes as a signal:** forced procedural votes (6 in 2026) show members contesting whether
  the Council meets on a topic at all.
- **GA second track:** amendments are much more common in the GA (e.g. in the Third Committee), so
  this scaffolding matters more there.

## Reason model

The task is extractive over a short, known text: given one linked statement, mark which sentences state
a reason. It needs no world knowledge and no generated text, which is where small fine-tuned models are
competitive (legacy approach §12; Ziems et al. 2024, Bucher & Martini 2024). The output is a set of
sentence ids, so it is verbatim by construction. Model choice, training and sources:
`reason_model_research.md`; the model plan before that research is kept there (section 0).

**Path** (the LLM is a teacher, a small model does the work):

1. **Definition and pilot:** write the definition (choice 8) with examples; two people label ~50
   statements at sentence level. If they don't agree well, fix the guideline first.
2. **Test set:** human-labelled and adjudicated, from held-out meetings (2026). Size: with a one-sided
   95 % bound, ≥95 % precision needs about **60 published reason sentences if none are wrong, ~125 at
   98 % observed precision, ~310 at 97 %**. Check whether 2026 alone yields that many; if not, also hold
   out late 2025. The test set is labelled **without showing the LLM pre-labels**, so annotators can't
   anchor on them.
3. **Rules:** high-precision cues ("because", "for these reasons", "we could not support … as") as the
   baseline and to pick sentences for labelling (the seed for active learning, step 8), never to build
   the test set (brief: weak supervision / Snorkel).
4. **Pre-labels:** one LLM run proposes labels for a few thousand sentences and marks hard cases;
   humans correct them; a corrected sample estimates how noisy the pre-labels are (brief: Pangakis &
   Wolken). LLM labels with low confidence go to humans first (research: Wang et al. 2021). The LLM
   never sees or produces anything that is shown in the app.
   *Done (24 Nov 2026):* Claude Code Sonnet subagents (`sc/reason/label_agents.py`, one Workflow) labelled
   a seeded 70 % of 2025 with guideline v0.3, then the other 30 % (same method, `--exclude`), so all
   357 statements of 2025 have labels; Sonnet was chosen after Opus, Sonnet and Haiku labelled
   check 2. The "Hard" mark is ticked on 93 % of statements, so it can't pick cases for humans yet.
   Numbers and decisions: `sc/reason/REASON_STATUS.md`.
5. **Train**, in this order (research §8). Context helps: "That is why we could not support the text"
   can't be labelled alone.
   - **Baseline without training:** the NLI checkpoint used zero-shot, next to the rules.
   - **A, joint statement tagger (primary):** the sentences of one statement joined with separators,
     one score per sentence from its separator token (research: Cohan et al. 2019);
     NLI-initialised DeBERTa-v3-base, overlapping windows where a statement is longer than 512
     tokens, class-weighted loss.
   - **B, pair format:** the statement with the target sentence marked, plus a hypothesis ("The
     speaker states a reason for its vote in the marked sentence"); same checkpoint (Laurer et al.'s
     setup, the one the NLI evidence covers).
   - **C:** tagger A on ModernBERT-base, the whole statement in one pass.
   - **Ablations:** contiguity penalty at decoding (Viterbi, after Lei et al. 2016) vs one threshold
     per sentence; whole statement vs neighbours only; seed ensemble.
   - **Recipe:** standard AdamW, more than 3 epochs, several seeds, optionally re-initialise the top
     layers (research: Zhang et al. 2021, Mosbach et al. 2021). Few-shot fine-tuning of the NLI
     checkpoint is the quick first version while labels are few.

   Fine-tuning a base model takes under an hour on the laptop GPU (RTX 3070 Ti, 8 GB); inference runs
   on CPU in milliseconds.

   **Training setup (approved and built 24 Nov 2026; `sc/reason/data.py`, `sc/reason/train.py`):**
   - *Dependencies:* a `reason` dependency group in `pyproject.toml` (torch, transformers,
     sentencepiece, protobuf, scikit-learn, numpy); torch from the PyTorch cu126 index on Linux and
     Windows (the laptop driver supports CUDA 12.7; newer wheels may need a newer driver), PyPI
     elsewhere. The Docker image (`uv sync --locked --no-dev`) does not install it. Run with
     `uv run --group reason …`; a plain `uv sync` removes the group.
   - *Base model:* `MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c`, pinned to commit
     `eff31bcd5e3d26a4246264878a14e937cc5d7fc0`. Weights are not in git (Hugging Face cache);
     fine-tuned models go to `data/sc_meeting_records/reason/models/<run>/` (gitignored).
   - *Code:* `sc/reason/data.py` (sentence table + labels → windows; train and dev only unless
     `predict --split test`, which writes ids and scores, no text) and `sc/reason/train.py`
     (`train`, `predict`, `zeroshot`).
   - *Model A:* `[CLS] After the vote. [SEP] s0 [SEP] s1 [SEP] …` (header only before/after the vote,
     no delegation, no vote); a linear head on each sentence's `[SEP]`; windows ≤ 512 tokens of whole
     sentences with half overlap, mean logit where a sentence is in two windows; BCE with
     `pos_weight` = negatives / positives; AdamW (encoder 2e-5, head 1e-4, weight decay 0.01, 10 %
     warmup, linear decay), 10 epochs, batch 4 × 2, bf16, 3 seeds; best epoch by dev average precision.
   - *Metrics on dev:* average precision, ROC-AUC, precision / recall / F1 / kappa at 0.5, P@1, Key@1.
     Dev labels are Sonnet's, so dev measures agreement with the teacher, not truth; Simon's blind
     test labels measure truth.
   - *Order:* dependencies + lock check → smoke test (10 statements, 1 epoch) → zero-shot baseline on
     dev → model A, 3 seeds → short report. B, C, calibration and threshold come after.
   - *Outputs:* `reason/runs/<run>/` with `config.json` (args, model and commit, label file
     SHA-256), `metrics.jsonl`, `dev_predictions.jsonl` (`threshold: null` until step 6).
   - *Done (24 Nov 2026), dev, mean of 3 seeds:* zero-shot NLI AP 0.25 (chance; base rate 0.22);
     model A with 10 epochs AP 0.40 (best epoch always the last, so too few); **model A with 20 epochs
     (now the default) AP 0.59, ROC-AUC 0.83, F1@0.5 0.60, kappa 0.47 against Sonnet, P@1 0.73**.
     Then on all of 2025 (272 train statements instead of 190; `A25-e20`): on the same 85 dev
     statements **AP 0.68 (old model 0.59), kappa 0.53, P@1 0.83**; best epoch now 10–12.
     Far from the target; next are more labels, B/C and calibration. Details: `sc/reason/REASON_STATUS.md`.
6. **Calibrate and choose the threshold:** temperature scaling on dev; the threshold on a calibration
   split separate from test, with a binomial bound corrected for the thresholds tried (fixed-sequence
   testing; research §7). Report on test: lower bound of precision of positives (Clopper–Pearson),
   coverage at the threshold, precision–recall curves. Not accuracy or macro-F1, which hide false
   positives when reasons are rare. 2026 is a shift from 2025: recheck calibration on it (label
   smoothing helps under shift, research: Desai & Durrett 2020).
7. **Robustness slices:** by delegation, topic, vote type, before vs after the vote, sentence length,
   explicit vs implicit cue, and sentences that need the previous sentence. Recheck calibration per
   slice and per year.
8. **Active learning and review queue:** after the first model, label in rounds the sentences it is
   least sure about, seeded from the rule hits; add random unlabelled sentences as weak negatives
   (research: Ein-Dor et al. 2020). Where the classifier and the LLM pre-label disagree, a person looks.
   That finds hard cases and grows the training data (the test set stays separate).

**Open avenues (not ruled out, each needs its own test against the primary model):**

| Avenue | When to try it | Evidence and cost (research) |
|---|---|---|
| **TAPT:** continued pretraining on unlabelled S/PV text, possibly with older S/PV and GA records (kNN-TAPT) | If A/C miss the target and errors look like domain vocabulary | Cheap (~60× cheaper than DAPT), often helps (Gururangan et al. 2020). Easy for ModernBERT; DeBERTa-v3 has no released MLM head, and TAPT replaces the NLI start |
| **DAPT** on a large UN/diplomatic corpus | Only if TAPT helps and more is needed | "Always helps" was refuted; corpora not close to the target can hurt |
| **Intermediate task** on argument-mining data (IBM Debater, UKP, Stab & Gurevych) | If NLI start is not enough | Untested for argument-mining data; intermediate tasks can also hurt (Pruksachatkun et al. 2020) |
| **Larger encoder:** DeBERTa-v3-large / Political DEBATE large (~304–435M) | If base models miss the target | Higher capacity; CPU is still fine at this volume; training on 8 GB needs mixed precision, small batches, gradient checkpointing |
| **Smaller encoder:** MiniLM, ELECTRA-small | Only if CPU time becomes a problem | No evidence gathered; not needed at ~4,000 sentences a year |
| **Decoder LLM fine-tuned with LoRA**, output = sentence ids | If encoders plateau below the target | Verbatim output must be enforced; heavier on CPU |
| **Distillation:** soft labels from the LLM teacher, or compressing a large model into a small one | Soft labels: if hard pre-labels are noisy. Compression: only with a larger model that is too slow | Wang et al. 2021 (teacher labels); compression not needed at base size |
| **Separate calibrator** for selective prediction | If the threshold gives too little coverage | Better coverage at fixed accuracy under shift (Kamath et al. 2020) |
| **SetFit** | Quick comparison with few labels | Preprint only; NLI few-shot has peer-reviewed support |

**Span experiment (optional, after the MVP):** label spans on a subset and compare, on the same split:
sentence-only classifier; BIO token tagger projected to sentences; start/end span extractor projected to
sentences; sentence classifier with an extra BIO head. Judge them on *sentence-level* precision at the
threshold and coverage (token F1 reported too, but it doesn't override). Span output becomes worth it only
if many sentences mix reason and non-reason text and showing the whole sentence misleads (brief).

**Every output row stores** model id and revision, threshold, run id and the text hash it was computed on.
A model change is a new run, never a silent regeneration.

## Provenance and versioning

- Store per record: UN symbol, source URL, download date, provisional or final, a hash of the text.
- Store per shown sentence: character offsets into that version.
- Re-fetch provisional records until the final version appears; transcripts are replaced by the record.
- If a record's text changes (correction, reissue), recompute links and reasons from it and drop the old
  outputs: no quote may outlive its source text.
- The catalogue's own copy of a record (attached to its speech-index entries) can be a different
  version from documents.un.org's (S/PV.9866: 14 vs 13 pages). Always quote from the one copy whose
  hash is stored.

## Failure modes and guards

| Failure | Severity | Guard |
|---|---|---|
| Words attributed to the wrong country (speaker boundary error) | **critical** | manual check of every explanation-of-vote turn in SC 80–81; the speaker order must match; cross-check with the library's speech index (in `sc/ingest/count.py` for Council members; it caught a misparsed heading in S/PV.10098) |
| Wrong country code | critical | closed, reviewed mapping table; unmapped → excluded and logged |
| Statement linked to the wrong vote event (amendment vs draft, wrong draft in a cluster) | high | event list per meeting (choice 5); `link_scope`; position check against *that* event's vote |
| Before-vote advocacy read as a stated position | medium | position rules separate "we will vote" from conditions and appeals; review all `differs` |
| Non-member or President's national statement handled wrongly | medium | flag non-members; detect "in my capacity as the representative of …" |
| Interpretation shown as the original words | low–medium | "Interpretation from French" label from `spoke_in` |
| Group statement read as one country's position | medium | `collective` flag, shown only on the speaker's row |
| Silence read as "no reason" | medium | three states per vote: statement / none found / record not available |
| A sentence that isn't a reason gets shown | medium | calibrated threshold with abstention; the full statement is always shown around it; can be switched off |
| Invented quote | eliminated | output is sentence ids from the source text |
| Stale text after a record is corrected | medium | text hash per record; outputs invalidated on change |
| Transcript errors (e.g. misheard draft symbols) | medium | "transcript" label; link via the record once it appears |

## Integration into Policy Pulse

- **The database has GA votes only today** (`resolution_outcomes.source_dataset = 'GA'` for all 20,833
  rows). SC votes, including failed drafts and vetoes, have to be ingested first, by `undl-ingest` or the
  new pipeline. If `undl-ingest` takes the library's voting data, it gets adopted resolutions and
  some failed drafts only; amendments, procedural votes and most failed drafts have to come from the
  records (`sc/` already extracts them).
- **Tables sketch** (written by the pipeline, owned by `undl-ingest` or its sibling):
  `sc_vote_events` (motion / amendment / draft, roll call, outcome), `meeting_statements` (one row per
  turn: meeting, seq, paragraphs, country, raw name, collective, spoke_in, text, hash),
  `statement_links` (the link row above), `statement_reasons` (sentence offsets, score, model, run),
  `statement_coverage` (per vote: record available / provisional / transcript only).
- **How the app reads tables:** there is no schema in the app. `db.read_table` (`db.py:104`) is a thin
  `pd.read_sql_table`, and `DataRepository._load_from_postgres` (`repository.py:204–236`) lists each of
  its 8 tables explicitly. Adding a table = one `read_table` call + an attribute + a key in `get_data()`
  + whatever `DataSnapshot` exposes.
- **Reload:** the reloader only watches `MAX(completed_at)` of successful `ingestion_runs` (`db.py:94`)
  and then rebuilds everything (`app/data.py` `reload_if_stale`). The pipeline must write a successful
  `ingestion_runs` row when it finishes, or the new tables stay invisible until the next vote ingestion.
- **Memory:** all data is loaded once per worker, no callback queries Postgres today, and each reload
  costs ~25 s CPU per worker. SC 80–81 text is small, so index and text can both live in the snapshot. If
  the text grows (more years, the GA), load only the link index and fetch text on demand. That would be
  the app's first request-time DB access, and it would need its own engine created after the fork, a
  timeout and a fallback message.
- **UI:** the existing views assume the 193 GA members and there is no single-resolution page.
  Candidates: an SC resolution card with its statements grouped by vote; a member's SC record. Build a
  Dash prototype that reads local files first to settle wording and layout (built, see "UI
  prototype"). Every panel says which records were searched and which aren't published yet.
  Statements are English only (official interpretation); say so.

## UI prototype

*Built Nov 2026 to discuss wording and layout before a model exists.* Page `/sc-statements` in the app
(`app/pages/sc_statements_page.py`, CSS `app/assets/sc_statements.css`). The URL is hidden (no navbar
link). The page reads the pipeline's JSON Lines files in `data/sc_meeting_records/` (or
`SC_DATA_DIR`) when it is opened. Where the files are missing, e.g. on the deployed app, it shows only
a "data not found" message.

**What it shows:** one fixed meeting, **S/PV.10046** (17 November 2025, the situation in the Middle
East, including the Palestinian question), one card: S/2025/748 → S/RES/2803(2025), adopted 13-0-2.
Until 24 Nov 2026 it was S/PV.10119 (11 March 2026; S/2026/155 → S/RES/2817(2026), adopted 13-0-2,
and the Russian draft S/2026/159, not adopted 4-2-9). It was moved because S/PV.10119 is the first
meeting of the blind test set: model output on it before Simon labels it would break the blind
labels. S/PV.10046 is in dev, so the model did not train on it. Move back after Simon's test labels.

- **Card header:** catalogue title, draft → resolution symbol, outcome and totals, date, record link,
  "Provisional record" label, sponsors (count, expandable list).
- **Rows:** all 15 members, grouped Yes → No → Abstain → Did not vote, A–Z inside each group. A row
  has a vote chip, the country and one line per linked statement, or "No statement found".
- **Statement line:** "before the vote" / "after the vote" tag, "Interpreted from <language>"
  when the member did not speak English, the highlighted sentence, link to the record.
- **Reason (model A, since 24 Nov 2026):** the page reads `reason/runs/<run>/predictions_*.jsonl`
  (from `reason_train.py predict`; run `A25-e20-s3`, the best dev seed, or `SC_REASON_RUN`) and the
  sentence table, filtered to the meeting. It shows the sentences with a score of at least 0.5
  (at most 3, in statement order, "…" for a gap) and a tag "Reason score 0.97". If no sentence
  reaches 0.5, the top sentence in grey with "Low score (0.31)". 0.5 is not a calibrated threshold
  (step 6 of the Reason model). The app does not need torch. In S/PV.10046 all 16 member statements
  have a sentence at 0.78 or more.
- **Fallback** (statement not in the sentence table or no predictions): the old placeholder, the
  sentence in which the delegation states its vote (the cue from `sc/ingest/positions.py`), else the first
  sentence, in grey with "No model score". The banner says the model is an early version (top
  sentence right in about 3 of 4 statements on dev) and repeats the "diplomatic acts" note.

**Follow-ups (not built):**

- **Group statements (important).** An A3 statement speaks for members that do not speak
  themselves. In S/PV.10119, Liberia speaks for the A3 (DR Congo, Liberia, Somalia), and DR Congo and
  Somalia show "No statement found". Target UI: "No statement of its own. Covered by group statement
  (A3) by Liberia." The sentence stays on the speaker's row only (Linking, point 7). The
  `collective` flag in `statements.jsonl` is not reliable enough for this. It is wrong in two
  directions:
  - **Missed:** the regex in `sc/ingest/statements.py` (`ON_BEHALF`) needs a capital letter after "on
    behalf of". Thus "on behalf of **the three** African members" does not match. About 25 A3
    statements in years 80–81 are missed, including Liberia in S/PV.10119.
  - **False:** "the resolution submitted by Bahrain on behalf of the GCC" marks France and Latvia
    (S/PV.10119) as group statements. They describe the sponsor.

  The A3 is the only standing voting group among Council members. About 35 of about 700 member
  statements linked to a vote are group statements, almost all A3/A3+. The membership is fixed per
  year (2025 A3+: Algeria, Sierra Leone, Somalia + Guyana; 2026 A3: DR Congo, Liberia, Somalia), and
  the speaker names the members ("namely … and my own country"). A table per year or a parser for the
  "namely" list is enough.
- **Non-member statements** (in S/PV.10119: Iran, Israel) in a separate section "Statements by
  non-members (no vote)".
- **Vote selector** over all 90 vote events, with the `event_id` in the URL.
- **Label for the President's national statement** ("spoke as President, in national capacity").
- **Stated-position check** on the line ("says: voted in favour ✓ matches the recorded vote").
- **Full statement** on click, with the sentence highlighted in it; links to the paragraph, not
  only to the record.
- **Read the reason scores from the Postgres tables** (see Integration), not from local files.

## GA second track

What the GA 79 work found, for when the GA follows (details: `legacy/vote_rationale_approach.md` §2,
§7, §11; data: `ga79_meeting_records_corpus.md`):

- **"Explain once" rule** (GA Rules of Procedure, Annex V, decision 34/401): a delegation explains its
  vote once, in the Main Committee *or* the plenary, unless its plenary vote differs. So for
  committee drafts the reasons are in the **committee** records, and a plenary explanation on a committee
  draft suggests the vote changed.
- **Committee records** of the 2nd–6th Committees are third-person **summary records**: never show
  them as quotes, label them "Secretariat summary", and train or calibrate on them separately.
- **Session 79 recorded votes by origin** (113 recorded, 223 without a vote): plenary 45, First Committee
  38, Third 15, Second 8, Fourth 4, Fifth 3, Sixth 0. The First Committee voting meetings (PV.14–33) are
  missing from the corpus.
- **The database holds final plenary votes only:** no committee, amendment or separate paragraph votes
  (`amended_draft` is set on 4 of 20,833 resolutions). A decision-level table (e.g. UNGA-DM's
  `decision_id` convention) is an open question.
- **Consensus resolutions** are coded `X` for every country, so the card says "Did not vote". Next to an
  explanation of position that is misleading; "adopted without a vote" would be right (a small fix
  worth doing on its own).
- **More statement types:** sponsors' introductions, explanations of position on consensus texts,
  dissociations from paragraphs, vote corrections ("had intended to vote in favour"), rights of reply
  (exclude or flag).
- **Parser quality:** speaker recall/precision 97–98 % (Fifth Committee 88 %), not good enough for naming
  a country without review.
- **Older sessions** are scanned PDFs with other layouts; pick a range of born-digital records rather
  than "all".
- **Who speaks** is skewed towards large and opposing delegations; avoid ranking language in any
  aggregate view.
- **Other sources that widen coverage** (checked Nov 2026):

  | Source | What it adds | Caveat |
  |---|---|---|
  | UN press releases (press.un.org, e.g. GA/DIS/3754–3759) | Same-day write-ups of every meeting, including the missing session-79 First Committee voting meetings, naming each speaker | Secretariat paraphrase, not an official record; the site blocks plain scripts, so check terms of use |
  | UN Transcripts (transcripts.un.org) | Speech-recognition transcripts with speaker labels and timestamps; all six committees from session 80, available within days | Unofficial, with recognition errors; session-79 committees not covered (session-79 plenary is) |
  | UN Web TV video | Older meetings incl. session-79 committees; our own Whisper run could fill gaps | Our own transcription and speaker attribution: a lot of work, not an official record |
  | Delegations' own texts (UNODA library, Reaching Critical Will, mission and ministry sites) | Full original text, often fuller than the record; Reaching Critical Will lists explanations per draft for the 2024 First Committee | Self-published and selective; may differ from what was said |
  | Committee reports (A/79/4xx) | Probably the recorded committee votes (to check) | Votes, not reasons |

  Rule for all of them: show the source type and keep it separate from the official record.

## Execution

| Step | Work | Exit criterion | Status (Nov 2026) |
|---|---|---|---|
| 0. Fetch | MARC search `191__c:{80,81} AND 191__a:S/PV*` → PDFs from documents.un.org. Rewrite resumption symbols (`S/PV.9908 (Resumption 1)` → `S/PV.9908(Resumption1)`), add retries, store the download date, the provisional flag and a text hash; re-fetch provisional records until final. Also the catalogue's drafts, voting data and speech index. | All 297 records for 2025 and the 2026 records downloaded, or listed as missing. | Built (`sc/ingest/fetch.py`, `sc/ingest/catalog.py`). 502 of 521 records downloaded; the 19 missing are the newest meetings, not yet published. |
| 1. Count | Vote events per year: drafts, amendments, procedural motions; unanimous, with abstentions or votes against, failed or vetoed; how many statements before and after each. | Go/no-go: is there enough material, and enough for a 2026 test set (see Reason model, step 2)? | Built (`sc/ingest/count.py`). 90 vote events (76 drafts, 5 amendments, 9 procedural); year 81: 246 member statements after a vote, 3,881 sentences (3,894 before the splitter fix of Nov 2026; the frozen table for the reason model counts 4,065 for 2026 because it also has the before-vote statements, see `sc/README.md`, "Known limits"). Go/no-go now hinges on the reason yield (step 6 pilot). |
| 2. Parse | Speaker turns (same format as GA records), the vote-event list, "before/after the voting" blocks, "spoke in", the President's national statements, non-member speakers. | Turns, events and blocks checked by hand on 10 records, including a multi-vote meeting such as S/PV.9866. | Built (`sc/ingest/statements.py`, `sc/ingest/record.py`): 13,970 statements from 473 records (333 national statements of the President); countries from headings or, where the heading has none, the cover page. Robust-parsing pass done (Nov 2026: clean text, `phrase()`, near-miss check; next ideas in `sc/README.md`, "Robust parsing"). Hand check of 10 records pending. |
| 3. Link + votes | Statements → vote event. Vote lists from the records reconciled with the library dataset. | 100 % of links checked; every vote difference explained. | Built (`sc/ingest/links.py`): 769 links; record and catalogue votes fully reconciled (catalogue errors in `sc/ingest/PECULIARITIES.md`). Link check pending (`links_review.csv`: 689 rows, the 655 about a draft vote first). |
| 4. Countries | Names in the record → ISO3 / the app's country codes, as a reviewed table. | Every name mapped and checked. | Built (`sc/ingest/countries.py`): 182 names, all mapped. Reviewed (Nov 2026): the 3 PDF typos (→ CAF, KGZ, SYR) and the 21 Council-member names, the ones that reach a vote. The 158 other names (non-members) are matched automatically, not yet reviewed. |
| 5. Position | Rules + comparison with the recorded vote of the linked event. | All mismatches reviewed; ≥97 % correct. | Built (`sc/ingest/positions.py`). Draft votes (scope): 306 of 593 member links state a position, all 306 match the recorded vote. All kinds: 316 of 702, 311 match, 0 differ, 5 `ambiguous` (one Guyana sentence about "the third amendment" in a cluster of five; reviewed, correct, see `sc/ingest/PECULIARITIES.md` 4.11). |
| 6. Reasons | Definition + two-person pilot (~50 statements) → test set from held-out meetings (labelled without the pre-labels) → rules + NLI zero-shot baseline → LLM pre-labels, corrected → fine-tune A/B/C (see Reason model, step 5) → calibrate → threshold with a bound → active-learning rounds. | People agree with each other; lower 95 % bound of precision ≥95 % on the test set with the cheapest model. | Training labels ready (24 Nov 2026). Sentence table frozen: `reason/sentences_v1.jsonl` (`sc/reason/sentences.py`), 9,842 sentences of 613 member statements on draft votes; train = 2025 before 1 Nov (272 statements, 4,465 sentences), dev = Nov–Dec 2025 (85, 1,312), test = 2026 (256, 4,065). Claude labels train and dev as teacher, never 2026. Label Studio tasks (`sc/reason/labelstudio.py`, `reason/labelstudio/`): `check` 20 train statements, `check2` 10 new train statements, `test` 50 statements of 2026 (842 sentences, **S/PV.10119 first**). **Check 1** (Simon vs Claude, v0.2): kappa 0.40 → guideline **v0.3** (`sc/reason/REASON_GUIDELINE.md`: the section 1 question is the only rule, examples not rules, Simon's decisions in the section 4 answers table). **Check 2**: Opus, Sonnet and Haiku subagents labelled it (Opus–Sonnet kappa 0.87); Simon blind (24 Nov): kappa 0.56 Opus, 0.59 Sonnet, 0.46 Haiku, 0.52 the Sonnet training labels; the models mark about 40 % more sentences (precision against Simon about 0.5, recall 0.7–0.75), mostly sentences next to the reason; guideline v0.4 (Simon's decisions on these types) tried on check 2: kappa 0.56 (recall 0.90, precision 0.47), no gain, not adopted; training labels stay v0.3. **Pre-labels**: Sonnet subagents (`sc/reason/label_agents.py`) labelled a seeded 70 % of 2025: 249 statements (train 190, dev 59), 4,131 sentences, 851 Reason; then the other 30 % (108 statements, 1,646 sentences, 398 Reason), so all of 2025 is labelled. Against Simon on the 10 check statements that are not in the guideline: kappa 0.53 (target 0.6; small sample, his labels are v0.2). Labels and sentence table are in git (`sc/reason/REASON_STATUS.md`). **Model A** (`sc/reason/train.py`, torch cu126 in the `reason` dependency group): on all of 2025 (`A25-e20`) dev AP 0.68, kappa 0.53, P@1 0.83 against the Sonnet labels (70 % only: AP 0.59; zero-shot NLI 0.25); not run on test. Next: Simon labels `test`; more labels (2024), B/C, calibration. State on one page: `sc/reason/REASON_STATUS.md`. |
| 7. Coverage | Per vote event: statement found / none found / record not available. | A report for the team. |
| 8. App | SC votes in `undl-ingest`, new tables, an SC view (resolution card with statements; member's SC record). Until then: a prototype reading local files. | Agreed with the `undl-ingest` owners. | Prototype built: `/sc-statements`, one fixed meeting (S/PV.10046, dev; was S/PV.10119 until it is labelled), Reason sentences from model A, reads the local JSONL files (see "UI prototype"). |
| 9. Later | Span experiment; GA second track; more years; reason categories only if validated. | Each with its own test set. |

## Related work to reuse or compare against

| Work | What it is | Use for us |
|---|---|---|
| Lundgren, *UN Security Council Vetoes Dataset* (v1, 6 Nov 2026, CC BY 4.0) | All 274 vetoed drafts 1946–2026 with votes, sponsors and **stated veto reasons** taken from the verbatim records (paraphrased; compiled with AI assistants, then reviewed) | Cross-check our failed-draft votes and veto statements; nearest precedent, but paraphrases where we quote |
| Sundström, Lundgren & Klamberg, *Debating Threats in the UNSC* (ISP 2026) | Hand-coded SC explanations of vote 1989–2019, four "bases of argument"; coders use only the record | Model for the annotation discipline; candidate ontology if reason categories come later; possible extra labelled data |
| Peez & Scherzinger (UNSC sanctions speeches) | GPT-4o mini zero-shot stance and argument coding; 75 % agreement with humans, humans κ = .64; compared with fine-tuned DeBERTa-v3 | Shows why an LLM alone isn't enough for ≥95 % precision, and how fuzzy category labels are |
| Diplomatic Pulse (UN) | Search engine over member states' press releases | **Not comparable** (different corpus and task; brief) |

Full references: brief (sources), `reason_model_research.md` (model choice and training) and
`legacy/research_report_justification_extraction.md`.

## Open questions
- Does `undl-ingest` load SC votes, and how are failed drafts, amendments and procedural votes stored?
  (Partly answered: the library's voting data doesn't have most of them, see choice 4. The library
  does add some failed drafts later as "work in progress": does it plan to cover all of them, and
  amendments?)
- How does the SC appear in the app, given that the existing views assume the 193 GA members?
- Who annotates, and how much time is there?
- Which years after 80–81?
- Who owns the pipeline: `undl-ingest` or a new repo?
- Statements before the voting: in the first release, or after-vote only? (Test subset: 8 member
  statements before a vote against 51 after, so after-vote only loses little; recheck on the full run.)
- How much context does the classifier see, and in which format? Joint statement tagger (A) or pair
  format (B), whole statement or neighbours only: the experiments in Reason model, step 5 decide.
  The research favours the whole statement but has no evidence for rare positives in speech.
- Is 2026 large enough for the test set, or does late 2025 have to be held out too?
- Terms of use: the library forbids automated downloads without approval; is our route (MARC API +
  documents.un.org) fine, and may we show full statement text or only excerpts + link?
- Further uses of the pipeline: sentence/span classification is very general. What else could it be used
  for? Has someone already done this at the UN? Are there other uses for it at the library?
