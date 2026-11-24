# Reason model: model choice and training (research)

*Nov 2026. A deep-research run (web search, 22 primary sources, 3-vote adversarial check of claims)
on choice 9 and "Reason model" in `vote_rationale_decisions.md`. The question: which model, how to
train it, whether to pretrain, whether pretrained models exist, whether to distil.*

**Key:**
- ✅ = passed the 3-vote adversarial check.
- 📄 = direct quote from the primary paper, not checked against counter-evidence.
- ⚠️ = preprint, or the venue is not confirmed.

**Correction to the run's own summary:** it said a statement has "5–6 sentences". The plan gives
246 statements and about 3,900 sentences for year 81, which is about **16 sentences per statement**.
The sections below use the corrected figure.

The plan now includes these results (`vote_rationale_decisions.md`, choices 7, 9, 10 and "Reason
model"). The plan as it was before this research is kept in section 0.

## 0. Original assumptions (plan before this research)

Copied from `vote_rationale_decisions.md` as it was before this research (Nov 2026), for reference.

- **Choice 7 (in part):** "The model sees the sentence plus its neighbours, **never the vote**."
- **Choice 9:** "**Reason model:** a rules baseline, then small fine-tuned classifiers running
  locally: DeBERTa-v3-base (~183M parameters), ModernBERT-base (~149M) and at least one much smaller
  model (MiniLM ~33M, or ELECTRA-small). An LLM is used only once, to pre-label training data. **We
  take the cheapest model that meets the target.**" *Why:* "Runs locally, gives the same output
  every time, costs almost nothing. With one sentence plus a little context, ModernBERT's long
  context probably doesn't help, so a small model may be enough (brief). The human-labelled test
  set decides, not the LLM."
- **Choice 10:** "**Publishing rule:** calibrate the scores on dev data (temperature scaling), then
  pick the threshold so that the **lower 95 % confidence bound** of precision on the test set is
  ≥95 %. Below the threshold, show no reason." *Why:* "≥95 % is a promise about what gets
  published, so it needs a confidence bound, not a point estimate. Raw model scores are often
  miscalibrated (brief: Guo et al.; selective classification)."
- **Reason model, step 5:** "**Train** DeBERTa-v3-base, ModernBERT-base and MiniLM/ELECTRA-small
  on sentence + previous/next sentence (context helps: "That is why we could not support the
  text" can't be labelled alone). SetFit can serve as a quick first version while labels are few.
  Fine-tuning a base model takes under an hour on the laptop GPU (RTX 3070 Ti, 8 GB); inference
  runs on CPU in milliseconds."
- **Reason model, step 6:** "**Calibrate and choose the threshold** on dev; report on test:
  precision of positives with bootstrap intervals, coverage at the threshold, precision–recall
  curves. Not accuracy or macro-F1, which hide false positives when reasons are rare."
- **Open question:** "How much context does the classifier see: neighbouring sentences or the
  whole statement (to test)?"
- **Execution, step 6:** "Definition + two-person pilot (~50 statements) → test set from held-out
  meetings → rules baseline → LLM pre-labels, corrected → fine-tune the three candidates →
  calibrate → threshold."

**What the research changed:** sentence + neighbours → the whole statement, scored per sentence;
plain DeBERTa → DeBERTa started from an NLI checkpoint; the small models and SetFit → open avenues;
"calibrate, then threshold" → a threshold chosen with a bound (calibration is still done, but it
does not give the guarantee). Pretraining and larger models were not rejected; they are open
avenues (decisions file, "Open avenues").

## 1. Short answer

| Question | Answer |
|---|---|
| Architecture | **One model reads the whole statement and gives a score to each sentence** ("Cohan-style" tagger). Contiguity comes from a decoding step, not from training. |
| Base model | **DeBERTa-v3-base, starting from an NLI checkpoint** (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c` or Political DEBATE base). ModernBERT-base is the main alternative. |
| Pretraining? | **No domain-adaptive pretraining (DAPT).** Task-adaptive pretraining (TAPT) on unlabelled S/PV text is only an optional test, in the ModernBERT arm. |
| Ready-made reason detectors? | **None of proven quality.** The nearest are NLI zero-shot checkpoints. |
| Distillation? | **LLM as teacher: yes** (this is already the pre-label step). **Compression to a smaller model (classic knowledge distillation): no.** The volume is too small to need it. |
| Threshold | Choose it with a bound on a separate split. The 95 % guarantee comes from counts, not from calibration. |

## 2. Architecture

- **Read the whole statement in one pass.** Join the sentences with `[SEP]` and classify each
  sentence from the encoding of its `[SEP]` token. This was state of the art on 4 datasets, with no
  hierarchical encoder and no CRF. ✅ [Cohan et al., EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1383/)
- **Most of the gain comes from cross-sentence context.** Without the context layer, F1 fell from
  92.6 to 90.0. ✅ [Jin & Szolovits, EMNLP 2018](https://aclanthology.org/D18-1349/)
- **A CRF adds little.** Removing it cost only 0.3–0.4 F1 (Jin & Szolovits). Cohan et al. found it
  "did not help" on top of the joint encoder. ✅ Caveat: both papers use scientific/medical
  abstracts in which every sentence has a label, not rare positives.
- **This format fits the output.** Each sentence gets its own label, so one sentence, a contiguous
  block, several separate blocks and "none" are all possible outputs.
- **Contiguity: use a decoding step.** Add a transition penalty like the one in
  [Lei et al., EMNLP 2016](https://aclanthology.org/D16-1011/) (λ₂·Σ|z_t − z_{t−1}|, with λ₂ = 2λ₁ in
  the paper) and decode with Viterbi over the sentence log-odds. No paper has tested this at
  sentence level, so test it as an ablation. ✅ (the facts; the transfer is our inference)
- **Do not use an unsupervised rationalizer** (Lei-style, trained end to end). It has high
  variance and needs careful tuning. ✅
  [Jain et al. (FRESH), ACL 2020](https://aclanthology.org/2020.acl-main.409). We have sentence
  labels, so we do not need one.
- **Length:** about 16 sentences at about 30 tokens is close to DeBERTa's 512-token limit. Cohan
  et al. state that sentences at the edge of a split lose context. 📄 Use overlapping windows for
  DeBERTa. This is a real point in favour of ModernBERT (8k context) for this task.
- **Pair format as a second option:** score one sentence at a time. The input is the whole
  statement with the target sentence marked, plus a hypothesis such as "The speaker states a reason
  for its vote in the marked sentence." This is the format that the NLI evidence (section 4)
  covers. It costs one forward pass per sentence, which is still trivial on CPU at this volume.
- **Evaluation framework for rationale/evidence extraction:**
  [ERASER, DeYoung et al., ACL 2020](https://aclanthology.org/2020.acl-main.408/) (most of its
  datasets treat rationales as sets of sentences). 📄 The specific IOU numbers that the run took
  from it were **refuted** (0–3). Do not quote them.

## 3. Base model

- **DeBERTa-v3-base and ModernBERT-base are at parity on GLUE** (88.1 vs 88.4; RoBERTa-base 86.4).
  The baselines were not re-run, so the gap is noise. ✅
  [Warner et al. (ModernBERT)](https://arxiv.org/abs/2412.13663) ⚠️ (the arXiv page shows no venue;
  reported as ACL 2025)
- **DeBERTa-v3 was more sample-efficient** in a controlled study with the same pretraining data.
  ModernBERT's advantage is speed. ✅
  [Antoun, Sagot & Seddah, IJCNLP-AACL 2025](https://aclanthology.org/2025.ijcnlp-long.164).
  Caveat: that study pretrained on French.
- **DeBERTa-v3 paper:** [He et al., ICLR 2023](https://iclr.cc/virtual/2023/poster/11295). The
  claim that "RTD pretraining is the main reason DeBERTa-v3 suits small data" was **refuted** (0–3).
- **ModernBERT is about 2× faster on GPU**, but the paper did not measure CPU. 📄
- **MiniLM / ELECTRA-small:** no verified evidence. The volume is about 4,000 sentences per year,
  processed offline, and a base model handles that on CPU in minutes. Recommendation: remove the
  small models from the main grid. Use one only if CPU time becomes a problem.

## 4. Pretraining and existing checkpoints

- **Start from an NLI checkpoint.** In
  [Laurer et al., *Political Analysis* 2024](https://doi.org/10.1017/pan.2023.20), DeBERTa-v3-base
  trained on 1.28 M NLI pairs did 10.7–18.3 F1-macro points better than classical models, across
  8 political-science tasks. With 500 labelled texts it matched classical models trained on about
  5,000. Their rule: NLI transfer helps when there is "little and very imbalanced data (≤1,000)",
  and plain fine-tuning catches up at ≥2,000. ✅ Rare positives put us in that regime.
  - Model: [`MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c)
  - Caveat: NLI did worse on abstract concepts ("traditional morality"). "An explicit reason for
    its own vote" may also be abstract. 📄
- **[Political DEBATE](https://arxiv.org/abs/2409.02078)** (Burnham et al., *Political Analysis*
  34, 2026): DeBERTa-v3 base (86M) and large (304M), starting from Laurer's models and further
  trained on PolNLI (more than 200k documents, 852 hypotheses). ✅ PolNLI has **no** justification
  or premise task. 📄 The encoders run much faster than Llama 3.1 8B, also on CPU. 📄 The claim that
  "it beats Llama 3.1 after 10–25 examples" was **refuted** (0–3).
- **Intermediate-task transfer (STILTs)** can help or hurt. Tasks that need inference (such as
  MNLI) transfer best. ✅
  [Pruksachatkun et al., ACL 2020](https://aclanthology.org/2020.acl-main.467/). That study did not
  test argument-mining datasets (IBM Debater, UKP, Stab & Gurevych), so a step through them is only
  an untested idea. The NLI checkpoints above are already a STILTs step.
- **DAPT:** the claim that "DAPT helps in all settings" was **refuted** (0–3). Corpora that are not
  close to the target can do worse than no adaptation. 📄
  [Gururangan et al., ACL 2020](https://aclanthology.org/2020.acl-main.740)
- **TAPT** (continued masked-language-model pretraining on the task's own unlabelled text) is about
  60× cheaper than DAPT and often as good. ✅ Adding nearest-neighbour unlabelled text (kNN-TAPT,
  e.g. older S/PV or GA records) did better than plain TAPT. 📄 But:
  - it is awkward for DeBERTa-v3, because the released checkpoint has no MLM head;
  - it competes with the NLI start, because continued pretraining replaces what the NLI training
    added.

  → Test it only in the ModernBERT arm.

## 5. Distillation and the LLM as teacher

- **LLM labels → small student works.** Small models trained on GPT-3 labels matched human labels
  at 50–96 % lower cost, and they did better than GPT-3 used directly. Sending the LLM labels with
  the lowest confidence to humans did better than either source alone. When the budget is large,
  human labels win. Gains were weaker on harder inference tasks (RTE). 📄
  [Wang et al., Findings of EMNLP 2021](https://aclanthology.org/2021.findings-emnlp.354). This is
  very close to step 4 of the plan.
- **Fine-tuned models do better than zero-shot LLMs on classification.** The LLMs reached only
  "fair agreement" with humans; the authors recommend LLMs as annotators that work with human
  teams. 📄 [Ziems et al., *Computational Linguistics* 2024](https://aclanthology.org/2024.cl-1.8)
- **Zero-shot LLM labels are far below 95 %.** Accuracy was 59–83 % on relevance tasks, and high
  agreement between runs shows consistency, not correctness. 📄
  [Gilardi et al., *PNAS* 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10372638)
- **Fine-tuned encoders beat zero-shot GPT-4/Claude** on political classification tasks, most of
  all on specialised tasks. ⚠️ [Bucher & Martini 2024](https://arxiv.org/abs/2406.08660) (preprint)
- **Distilling step-by-step**
  ([Hsieh et al., Findings of ACL 2023](https://aclanthology.org/2023.findings-acl.507)): a 770M T5
  beat 540B PaLM few-shot. It needs a seq2seq student that generates rationales. 📄 For a verbatim
  encoder this would be at most an auxiliary loss. Not worth it.
- **Classic knowledge distillation** (Hinton, DistilBERT, TinyBERT) makes a model smaller. We do
  not need that at this volume.
- **Recommendation (no citation):** label the test set without showing the LLM pre-labels. If
  annotators see them, they can anchor on them, and the test set is then no longer independent.

## 6. Training recipe with few labels

- **Use standard AdamW with bias correction, train longer than 3 epochs, and try re-initialising
  the top layers.** Special stabilisers (mixout, layer-wise LR decay) add little once this is done.
  📄 [Zhang et al., ICLR 2021](https://arxiv.org/abs/2006.05987);
  [Mosbach et al., ICLR 2021](https://arxiv.org/abs/2006.04884). Run several seeds; a seed ensemble
  is also possible.
- **Active learning helps most in our exact setup:** a seed set from keyword rules with imbalanced
  classes. F1 rose 4–8 points over random sampling, mostly through recall. If the positive class is
  ≤15 %, add random unlabelled sentences as weak negatives (a rare positive class makes them almost
  always negative). 📄 [Ein-Dor et al., EMNLP 2020](https://aclanthology.org/2020.emnlp-main.638)
- **SetFit** is not verified, and the paper is an arXiv preprint ⚠️. Few-shot fine-tuning from the
  NLI checkpoint has peer-reviewed support (Laurer et al.). Use that as the quick first version
  instead of SetFit.

## 7. Threshold and the 95 % guarantee

- **Temperature scaling does not change the ranking** of the sentences, so it does not change
  precision at a given coverage. 📄
  [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) It makes the scores
  readable as probabilities, but the guarantee comes from the counts on the test set.
- **Temperature scaling works in-domain; under shift, label smoothing helped more.** ✅
  [Desai & Durrett, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.21) The claim that
  "fine-tuned transformers are well calibrated out of the box" was **refuted** (1–2). Do not rely on
  raw softmax scores.
- **A threshold chosen from the point estimate is not safe.** Such a naive threshold missed the
  target risk in more than 50 % of 1,000 random splits. Choose the threshold with a binomial bound
  and a correction for multiple testing. 📄
  [Geifman & El-Yaniv, NeurIPS 2017](https://papers.nips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf)
  Fixed-sequence testing has more statistical power than Bonferroni, and the same method controls
  the false discovery rate when several sentences are marked. 📄
  [Angelopoulos et al., "Learn then Test"](https://arxiv.org/abs/2110.01052) ⚠️ (venue not confirmed)
- **Models are overconfident under shift.** A separate calibrator improved coverage at fixed
  accuracy (56 % vs 48 % answered at 80 % accuracy). 📄
  [Kamath et al., ACL 2020](https://aclanthology.org/2020.acl-main.503) The 2025→2026 split is a mild
  shift, so check calibration again on 2026.

## 8. Experiments in order

1. Rule baseline, and the NLI checkpoint used zero-shot (no training).
2. **A:** joint statement tagger, NLI-initialised DeBERTa-v3-base, overlapping windows,
   class-weighted loss.
3. **B:** pair format from the same checkpoint (Laurer's setup).
4. **C:** the tagger on ModernBERT-base (full statement), with and without TAPT.
5. Ablations: Viterbi transition penalty vs one threshold per sentence; seed ensemble; context
   window vs whole statement (an open question in the plan).
6. Active-learning rounds seeded from the rule hits.
7. Pick the cheapest model whose lower bound is ≥95 % on 2026, at the most coverage.

**Ranking:** A ≈ B > C > SetFit > small encoders > a decoder LLM with LoRA (verbatim output and CPU
are harder) > unsupervised rationalizer. The order of A and B is a hypothesis: the NLI evidence
covers B, not A.

## 9. Changes made to `vote_rationale_decisions.md` (Nov 2026)

- **Choice 7:** the model sees the sentence in its statement (whole statement or neighbours, to
  test).
- **Choice 9:** primary model is NLI-initialised DeBERTa-v3-base as a joint statement tagger;
  ModernBERT-base is the main alternative; MiniLM/ELECTRA move to "Open avenues".
- **Choice 10:** the guarantee comes from a threshold chosen with a bound; temperature scaling
  stays for readable scores.
- **Reason model, steps 2–8:** test set labelled without the LLM pre-labels; experiments A/B/C;
  training recipe; bounded threshold; active learning.
- **New "Open avenues" list:** pretraining (TAPT/DAPT), intermediate tasks, larger models, smaller
  models, LLM with LoRA, soft-label or compression distillation, separate calibrator, SetFit.

## 10. Gaps and open questions

- These points have no peer-reviewed evidence in this run: SetFit, soft vs hard labels from an LLM,
  argument-mining data as an intermediate task, LoRA decoder models.
- All sequential-sentence-classification evidence comes from abstracts in which every sentence has
  a label, not from rare-positive extraction in political speech.
- GLUE comparisons use full training data; they say little about small-data performance or
  calibration.
- Does the pair format or the joint tagger give better precision at fixed coverage when positives
  are rare?
- How much do human-corrected LLM pre-labels add over human labels only?
- How many 2026 positives above the threshold are needed for the lower bound, and does that make
  active learning necessary?
- Does a sentence-level transition penalty help on real UN statements?

### Claims the run refuted (do not repeat)

| Claim | Vote | Source |
|---|---|---|
| DAPT improved all domains and settings, so it suits UN text with few labels | 0–3 | Gururangan et al. 2020 |
| Fine-tuned transformers are well calibrated out of the box | 1–2 | Desai & Durrett 2020 |
| DEBATE models beat Llama 3.1 after 10–25 examples | 0–3 | Burnham et al. |
| RTD pretraining is the main reason DeBERTa-v3 suits small data | 0–3 | He et al. 2023 |
| ERASER IOU numbers (BERT-to-BERT 0.835 vs Lei 0.218 on FEVER) | 0–3 | DeYoung et al. 2020 |
| Humans strongly prefer contiguous rationales (accuracy–coherence trade-off) | 1–2 | Jain et al. 2020 |
