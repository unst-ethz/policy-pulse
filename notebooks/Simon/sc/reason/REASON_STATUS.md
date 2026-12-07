# Reason model: state of the work (24 Nov 2026)

A one-page snapshot of plan step 6 (stated reasons), with the commands to run it again. The plan and
the reasons for each choice are in `../../vote_rationale_decisions.md`; the labelling rules are in
`REASON_GUIDELINE.md`. Update this page when the state changes.

## In short

- **Labels:** all 357 member statements of 2025 have Sonnet labels (guideline v0.3). Simon labelled
  20 + 10 train statements to check them. The teacher agrees with Simon at kappa 0.52–0.59 (target
  0.6). The 2026 test set is not labelled yet.
- **Model A** (DeBERTa-v3-base from an NLI checkpoint, one score per sentence) is trained on all of
  2025: dev AP 0.68, kappa 0.53, P@1 0.83 **against the Sonnet labels**. Not run on test.
- **Main target not measured yet:** ≥ 95 % precision (lower 95 % bound) against Simon on the test
  set. On dev, against Sonnet, the model reaches only about 85–88 % even at a 0.99 threshold.
- **Prototype:** `/sc-statements` shows model A's sentences (run `A25-e20-s3`) for the dev meeting
  S/PV.10046.
- **Next:** Simon labels `test` (blind). That decides what comes next.

## Targets and where we are

| Target (plan: choices 10, 11; step 6) | Value | State |
|---|---|---|
| Published reason sentences, precision | lower one-sided 95 % bound (Clopper–Pearson) **≥ 95 %**, on Simon's blind 2026 test set, threshold chosen with a binomial bound; below it the app shows nothing | **Not measured** (test not labelled). Dev against Sonnet: 0.76–0.80 at ≥ 0.98, 0.84–0.88 at ≥ 0.99 |
| Size for that bound | ~60 published sentences with no error, ~125 at 98 % observed, ~310 at 97 % | — |
| Labels: people agree | kappa **≥ 0.6**, Simon against the teacher | **0.52** (training labels on check 2), 0.53 (check 1) — below |
| Model choice | the cheapest model that meets the precision target | only model A so far |
| Also reported | coverage at the threshold, precision–recall curves | — |

## Data and labels

| Item | State |
|---|---|
| Sentence table | `sc_reason_sentences` version 1, frozen: 9,842 sentences, 613 member statements on draft votes |
| Splits | train = 2025 before 1 Nov (272 statements, 4,465 sentences); dev = Nov–Dec 2025 (85, 1,312); test = 2026 (256, 4,065) |
| Training labels (v0.3, Sonnet subagents) | label sets `agent_2025_2025-70-v03-sonnet-r1` (249 statements) + `agent_2025_2025-30-v03-sonnet-r1` (108) = all of 2025: train 945 Reason, dev 304 Reason (about 21–24 %) |
| Human labels | label sets `human_check` (check 1, 20 statements, v0.2), `human_check2` (check 2, 10 statements, blind, v0.3) |
| Test labels | **open:** Label Studio `test_tasks.json`, 50 statements of 2026, 842 sentences, S/PV.10119 first; Simon only, blind |
| Guideline | **v0.3 is used** for all training labels. v0.4 (Simon's check 2 decisions) was tried on check 2 and gave no gain; the file `REASON_GUIDELINE.md` and `GUIDELINE` in `labelstudio.py` now say 0.4. **Decide v0.3 or v0.4 before the next Sonnet run.** |

**Agreement with Simon on check 2** (185 sentences, Simon blind):

| Labels | Kappa | Precision | Recall |
|---|---|---|---|
| Sonnet v0.3, training labels | 0.52 | 0.50 | 0.70 |
| Sonnet v0.3, check 2 run | 0.59 | 0.56 | 0.75 |
| Opus v0.3 | 0.56 | 0.52 | 0.75 |
| Sonnet v0.4 | 0.56 | 0.47 | 0.90 |

The teacher finds Simon's reasons but marks about 40 % more sentences: in long supportive
statements Simon marks the 2–3 main sentences, the guideline says "label every sentence that gives a
reason". Opus is not better than Sonnet. Check 2 is now tuning data, not a clean test.

Where they disagree (sentence ids in the label set `human_check2`):
- The models also mark the sentences next to a reason that restate or judge it
  (S/PV.10006#s17:9–10).
- The models mark a description of the situation before the reason (S/PV.9860#s4:7–8) and pride or
  solidarity framing (S/PV.10009#s5:0, 29).
- Simon marks some features of the text that the models leave out (S/PV.10009#s5:17, 26).

## How the labels were made

- **Claude Code subagents, not the API** (no key needed). Each subagent gets one prompt file: the
  instructions, guideline sections 1–4 and 5 statements as Simon sees them in Label Studio (header and
  numbered sentences, no vote, no draft text). It writes one JSON file per statement; `collect`
  checks the files and writes the label rows.
- **Teacher: Sonnet.** On check 2, Opus and Sonnet agree at kappa 0.87, Haiku is further off
  (0.71–0.72).
- **Two runs cover all of 2025:** `2025-70-v03-sonnet-r1` (`--frac 0.7`, seed 20261126, the 30 check
  statements always in) and `2025-30-v03-sonnet-r1` (`--exclude` the 249 statements of the first
  run; the instruction part of the prompts is byte for byte the same). In total 72 subagents, about
  3.7M tokens, no retries, no errors, about 3 minutes.
- **Contamination:** the 10 statements in the answers table of guideline section 4 are in every
  prompt, so only the other 10 check statements and check 2 measure the labels.
- **"Hard / unsure" gives no signal:** it is ticked on 93 % of statements.
- **Reason per statement:** median 3, maximum 18 (the guideline expects 0–5); 21–24 % of the
  sentences are Reason.
- **Label rows** have `sentence_id`, `statement_id`, `k`, `set`, `label` (Reason or Key reason = 1),
  `key`, `statement_no_reason`, `statement_hard`, `note`, `annotator`, `source` (`human` / `llm` /
  `llm-subagent`), `guideline`, `sentences_version`, `labelled_at`; agent rows also `why`, `run`,
  `prompt_sha256`. Join to the text by `sentence_id`.
- **Not in git (since commit a56aa91):** the labels (`sc_reason_labels`) and the sentence table
  (`sc_reason_sentences`, `sc_reason_versions`) are only in MongoDB and in the backups
  (`python -m sc.db backup` → `data/sc_meeting_records/backup/`, gitignored). The old label files
  and `sentences_v1.jsonl` are in the git history before a56aa91. Only the Label Studio task
  files (`reason/labelstudio/`) are still in git (added with `git add -f`).

## Models

Base model: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c` (commit `eff31bcd…`, from the
Hugging Face cache, not in git). The NLI head is dropped. Settings (all runs): input `[CLS] <Before|After> the vote. [SEP] s0 [SEP] s1 …`, a linear head on each
`[SEP]`, windows ≤ 512 tokens with half overlap, BCE with `pos_weight`, AdamW (2e-5 encoder, 1e-4
head), batch 4 × 2, bf16, best epoch by dev AP, 3 seeds. RTX 3070 Ti laptop GPU, about 39 s per
epoch on all of 2025.

| Run | Train labels | Dev AP | kappa@0.5 | P@1 | Key@1 | Best epoch | Note |
|---|---|---|---|---|---|---|---|
| `zeroshot-nli` | none | 0.25 | −0.03 | 0.29 | 0.15 | — | chance level; old 59 dev statements |
| `A-s1..3` | 70 % (190 train) | 0.40 | 0.26 | 0.50 | 0.24 | 10 (last) | too few steps; old 59 dev statements |
| `A-e20-s1..3` | 70 % (190 train) | 0.59 ± 0.06 | 0.46 | 0.75 | 0.40 | 16–20 | all 85 dev statements |
| **`A25-e20-s1..3`** | **all of 2025 (272 train)** | **0.68 ± 0.04** | **0.53** | **0.83** | **0.44** | 10–12 | all 85 dev statements; current; s3 in the prototype |

All scores are against the Sonnet labels (dev is teacher-labelled). Each run: a document in `sc_reason_runs`
(config with label and sentence-table SHA-256, metrics per epoch, dev predictions without text);
`reason/models/<run>/`, 710 MB each, 6.4 GB in total (the `A-s*` and `A-e20-s*` models can be
deleted).

**Precision on dev against Sonnet, `A25-e20`, by threshold** (3 seeds):

| Threshold | Precision | Sentences above | Recall |
|---|---|---|---|
| 0.5 | 0.57–0.62 | ~350 | 0.66–0.71 |
| 0.95 | 0.70–0.74 | 193–217 | 0.45–0.53 |
| 0.98 | 0.76–0.80 | 123–156 | 0.31–0.41 |
| 0.99 | 0.84–0.88 | 44–104 | 0.12–0.30 |
| top sentence per statement, ≥ 0.98 | 0.83–0.86 | 58–66 of 85 statements | — |

Seed 3 has 37 of 37 correct at ≥ 0.995 (lower bound about 92 %); the other seeds do not reach it.

## What we learned

1. **Zero-shot NLI does not work here** (AUC 0.49): the NLI start gives no ready answer, the head
   learns the task from the labels.
2. **The first runs had too few steps:** 10 epochs = 370 steps, best epoch always the last. 20
   epochs: AP 0.40 → 0.59.
3. **More data helps:** 190 → 272 train statements: AP 0.59 → 0.68 on the same dev statements, more
   than the seed spread. The curve is still going up.
4. **With more data the model overfits after about epoch 10** (training loss about 0.02). Use
   `--epochs 12`.
5. **The scores are over-confident** (top scores 0.97–0.99 on S/PV.10046): not usable as
   probabilities before calibration (temperature scaling, plan choice 10).
6. **The teacher is the limit:** the model learns Sonnet, and Sonnet agrees with Simon at kappa
   0.52 with precision about 0.5. A perfect copy of Sonnet does not reach 95 % precision against
   Simon at sentence level; whether the top, high-score sentences do is open.
7. **Guideline changes from 10 statements are risky:** v0.4 fixed the two cases it was written for,
   but its new rule made Sonnet label too much elsewhere.

## Open decisions (Simon)

- **Guideline for the next Sonnet run:** v0.3 (used now) or v0.4, or a v0.5 "label only the main
  reason sentences" (needs a new blind check 3, because check 2 is used).
- **What the app shows:** only the top sentence above a high threshold (fewer statements, higher
  precision) or 1–3 sentences. The test set measures both.
- **Delete old models** (`A-s*`, `A-e20-s*`, 4.3 GB)?

## Next steps (in order)

1. **Simon labels `test`** (blind; S/PV.10119 first). Then: model A on test, precision against
   Simon with the lower bound, coverage; the prototype can move back to S/PV.10119.
2. **Calibration and threshold** on a calibration split (temperature scaling; binomial bound).
3. If the target is missed: **more labels** (2024: fetch and parse, sentence table v2, Sonnet),
   a better teacher signal (v0.5 or Simon's corrections), then **model B/C**, a larger encoder (plan,
   "Open avenues").
4. Error analysis on dev (which sentences are false positives).

## Rules that stay

- Claude never reads 2026 (test) text; only Simon labels test, blind, without pre-labels.
- No model output for a test meeting is shown before Simon has labelled it.
- Every run records the label files, their SHA-256, the sentence table and the git state.

## Commands

Run from `notebooks/Simon`. A plain `uv sync` removes the dependency groups again.

```bash
uv sync --group reason --group notebooks                          # once
uv run python -m sc.reason.sentences                              # check the frozen table
uv run python -m sc.reason.labelstudio convert <export>.json --set check   # Simon's labels
uv run python -m sc.reason.label_agents prompts --set 2025 --frac 0.7 --run 2025-70-v03-sonnet-r1
# main session: one Sonnet subagent per prompt file, as a Workflow
uv run python -m sc.reason.label_agents collect --run 2025-70-v03-sonnet-r1 --annotator subagent-sonnet
uv run --group reason python -m sc.reason.train zeroshot          # NLI baseline on dev
uv run --group reason python -m sc.reason.train train --name A25-e20 --epochs 20 --seeds 1 2 3  # default labels: both v0.3 files
uv run --group reason python -m sc.reason.train report --prefix A25
uv run --group reason python -m sc.reason.train predict --run A25-e20-s3 --split dev   # scores into the statements (the prototype reads them)
```

For the other 30 % of 2025, run `prompts` and `collect` again with `--exclude` and the file of the first
run (label set `agent_2025_2025-70-v03-sonnet-r1`).
