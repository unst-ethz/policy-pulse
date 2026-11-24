# Evidence-Grounded Extraction of Public UN Voting Justifications

> **Legacy (Nov 2026).** Broad research report on extracting stated justifications (retrieval pipeline, LLM extraction + verifier, category taxonomy, related UN datasets). Background only; its retrieval/LLM pipeline was replaced by structural linking + a small classifier. Current plan: `../vote_rationale_decisions.md`.

## Executive summary

For your chosen methodology—**recovering what states publicly say explains or qualifies their vote**—the literature points toward a fairly clear methodological hierarchy.

The closest conceptual benchmark is **Sundström, Lundgren, and Klamberg’s work on UN Security Council explanations of vote**. Their key methodological choice is not sophisticated NLP but disciplined evidence coding: they code what delegations say in the meeting record, distinguish several *bases of argument*, use the documentary record longitudinally to resolve references, and explicitly avoid importing explanations from news coverage or researchers’ contextual knowledge. That is almost exactly the epistemic boundary your project should preserve: **“publicly stated justification” is an observable textual construct, not an inferred latent motive**. Their annotation framework therefore makes an excellent starting ontology. [1]

The closest computational precedent I found is **Peez and Scherzinger’s 2026 study of UN Security Council sanctions discourse**. They filter 106,302 UNSC speeches down to 7,169 sanctions-related speeches using keyword-in-context rules, then use GPT-4o mini zero-shot with temperature 0 to classify stance and extract other attributes, including a summary of the main argument. They validate against 100 speeches independently coded by two authors and a research assistant; GPT agreement with the human-coded benchmark was 75%, while human intercoder reliability was Fleiss’ κ = 0.64. They also compare zero-shot and fine-tuned DeBERTa-v3, use alternative prompts, expert interviews, substantive checks, and high-salience subsets. [2] That is strong evidence that LLM annotation is viable on diplomatic text, but **75% accuracy is not good enough to let an unconstrained LLM generate your final justification dataset by itself**.

The other major UN datasets serve different roles. **UNGA-DM** is the best of the reviewed resources for reconstructing the *decision process*: it includes final passage, amendments, separate votes, motions, failed proposals, consensus and non-recorded decisions, and distinguishes original from later amended votes. Through session 76 it contained 1,110 resolution-related recorded votes absent from the widely used Bailey–Strezhnev–Voeten data plus 15,302 non-recorded/consensus decisions. [3][4] **Bailey, Strezhnev, and Voeten**, by contrast, infer latent foreign-policy preferences from roll-call voting using a dynamic ordinal spatial/IRT model with repeated or closely comparable resolutions as intertemporal bridges; this is useful contextual information but it does not recover stated reasons. [5] **Jankin, Baturo, and Dasandi** show how UN speech text can be scaled, topic-modeled, and used predictively, while **Arias** shows how resolution texts can be processed for references, topics and textual similarity. Neither directly solves explanation-of-vote extraction. [6][7]

For your session-79 corpus, my recommended architecture is therefore:

> **structured decision linkage → hybrid passage retrieval → explicit evidence-span extraction → constrained justification classification → optional one-sentence abstraction → independent entailment/attribution verification → calibrated abstention → human audit**

This is preferable to “RAG over all UN documents and ask an LLM why country X voted Y.” Retrieval-augmented generation can ground outputs in supplied sources, but attribution itself remains a nontrivial evaluation problem: AIS formalizes the requirement that claims about the external world be verifiable against identified sources, FActScore evaluates the fraction of atomic claims supported by a reliable source, and AttributionBench found that even strong automatic attribution evaluators remained imperfect. [8][9][10]

A central design recommendation is to **hide the recorded vote from the first extraction pass**. Otherwise the model can reverse-engineer a plausible explanation for a known “No” or “Abstain.” First ask whether the text itself contains an explicit position/reason; only afterward compare the extracted stance with the recorded vote. This directly targets the failure mode that matters most for your project: plausible but unsupported rationalization.

For validation, I would start with roughly **500 manually annotated country–decision cases**, with approximately 200 double-coded, stratified across Yes/No/Abstain, committees, verbatim/summary records, direct explanations of vote versus difficult negatives, and resolutions with multiple nearby drafts. That is not a universal statistical minimum; it is a practical starting point. If the main metric is around 90%, 500 independent cases give a binomial standard error of about 1.3 percentage points, although category-specific metrics require enough examples of each rare class. If you later fine-tune a multi-class model rather than primarily evaluating zero/few-shot extraction, 1,000–2,000 labeled examples would be substantially safer.

The strongest publishable contribution would not be “an LLM explains UN voting.” It would be **a provenance-preserving dataset and validated method for recovering states’ publicly stated voting justifications at scale**, where every substantive label can be traced to exact meeting-record evidence and the system is explicitly permitted to return *no explicit justification found*.

## Evidence base: what the relevant UN literature actually does

The papers you named fall into four different methodological families: direct coding of explanations, reconstruction of voting decisions, inference of latent political preferences, and text-as-data analysis of speeches or resolutions. Treating them as if they all measure “motivation” would blur an important distinction.

| Paper / project | Data | Exact method | Labels / outputs | Evaluation / validation | Code / data availability |
|---|---|---|---|---|---|
| **Sundström, Lundgren & Klamberg, _Debating Threats in the UNSC_** | UNSC explanations/statements surrounding votes, 1989–2019; meeting-member unit, covering all 15 Council members in selected threat-related debates | Manual coding by a seven-person research team. Meetings selected using explicit criteria for threats/norm violations. Coders use the Council record longitudinally to interpret references but are instructed not to use outside media/research. Multiple argument bases can be present. [1] | Four principal bases: **factual/empirical circumstances; legal argument about the norm allegedly violated; legal argument about legality of proposed Council action; policy grounds for/against action**. Also codes norm violations and violators. [1] | Some material independently coded by multiple coders; coder distributions compared and deviations investigated; within-coder consistency also checked across time. This is primarily substantive/manual validity rather than predictive ML evaluation. [1] | Public codebook and journal supplementary materials are available; no automated model is central to the study. |
| **Fjelstul, Hug & Kilby, UNGA-DM** | UNGA plenary resolution-related decisions from 1946 onward; paper covers through regular session 77, database updated separately | Combines UN Digital Library, _Index to Proceedings_ and meeting records. ICPSR supplies earlier roll calls; later sessions are extracted from meeting records. Lower-quality historical PDFs required extensive manual correction; higher-quality later records permit more automation. Disagreements across sources are resolved against meeting records, including other language versions where necessary. [3] | Decision type, proposal/draft, final passage, amendment, motion, separate vote, passed/failed, recorded/non-recorded/consensus, individual country vote, original/amended vote | Cross-source reconciliation and direct comparison with BSV. On overlapping decisions, country-vote agreement is 99.5%; main differences arise from coverage. [3] | Public database/codebook and downloadable data. Its strength is **decision reconstruction**, not motivation coding. [4] |
| **Bailey, Strezhnev & Voeten** | Historical UNGA roll-call votes | Dynamic ordinal spatial/IRT model. Repeated or highly comparable resolutions serve as bridge observations so countries’ ideal points can be compared across years; estimation code uses a custom MCMC/Gibbs-style implementation in R/Rcpp. [5] | Continuous latent foreign-policy ideal point, interpreted around alignment with the US-led liberal order | Posterior uncertainty plus substantive/construct validation and applications in the original paper. The model estimates preferences; it does **not** identify the textual reason for an individual vote. | Public GitHub code and data/Dataverse materials. [5] |
| **Jankin, Baturo & Dasandi, UN General Debate Corpus** | Annual General Debate speeches, historically back to 1946; paper analyzes 1946–2023 | Historical documents were OCRed/cleaned with substantial manual quality control. Applications include word-frequency analysis; **KeyATM** with 18 topics (17 SDGs plus residual); **Wordscores** using US/Russian texts as reference points; and a **random forest** predicting responses to Russia’s 2014 actions. [6] | Topic proportions; ideological text scores; predictive outcomes such as vote on resolution 68/262 and sanctions response | Random-forest out-of-bag error is reported; vote prediction OOB error was 35.23%. They also inspect variable importance. [6] | Corpus, codebook and replication materials available through public repositories/Dataverse; current releases extend beyond the paper’s 2023 cutoff. |
| **Arias, _The textual dynamics of international policymaking_** | 17,324 adopted UNGA and UNSC resolutions, 1946–2018 | Scrapes/collects official resolution texts, OCRs older scans, cleans them with period-specific rules/regex, then extracts **132,881 cross-resolution references**, topic structure and measures of textual similarity; structural topic modeling and text-alignment methods support substantive analyses. [7] | Resolution references, topics, similarity/alignment measures | Corpus is cross-validated and empirical applications test relationships between textual features and political support. The method works on legislative text rather than speech-level justifications. [7] | Data/codebook and replication materials are publicly distributed by the author/PRIO. |
| **Peez & Scherzinger, 2026** | 106,302 UNSC speeches, 1992–2023; after filtering guests/presiding statements and keyword retrieval, 7,169 sanctions-related member speeches | Rule-based candidate selection around `sanction*`/`embargo*`; manual check that retained speeches concern sanctions; GPT-4o mini **zero-shot**, temperature 0. Ten variables from main/alternative prompt sets; outputs include supportive/neutral/opposed stance, sanction type, salience, target, and main argument. [2] | Stance, sanction type, salience, target, argument summary | Three humans independently code a random 100 speeches; GPT accuracy 75%, human Fleiss κ=.64. Also expert interviews, descriptive/keyness checks, alternative prompts, high-salience robustness checks, and zero-shot/fine-tuned DeBERTa-v3 comparison. [2] | Exact prompts and replication code are reported in supplementary/replication material. |
| **Sakamoto, _Threat Conceptions in the UNSC_** [11] | Tens of thousands of substantive UNSC speeches, 1990–2019 | Filters procedural material, performs NLP preprocessing, named-entity/POS/phrase processing, learns distributional word representations, then measures semantic proximity of concepts to “threat.” | Semantic “threat” associations and conceptual patterns rather than vote explanations | Human substantive interpretation/robustness of embedding-derived patterns; unsupervised measurement rather than a gold-standard extraction task. | Public research dataset/replication materials accompany the study. |
| **Lundgren, UNSC Vetoes Dataset, 2026** | All 274 vetoed drafts from 1946 through 30 Oct. 2026; 332 member veto instances | Particularly relevant recent precedent: votes, sponsors and **stated veto reasons** are taken from verbatim Council records/drafts; AI research assistants compiled records, followed by separate source-review passes. [12] | Structured veto metadata and paraphrased stated reason | Three additional AI coders independently recoded all drafts without seeing original codes: >99% match for region/type, 88–92% for issue area, Krippendorff α=.89 for issue area. [12] | Version 1 released 6 Nov. 2026 under CC BY 4.0 with CSV, JSON, codebook, vignette and R package. [12] |

The most important methodological lesson from this table is that **Sundström et al. and Peez–Scherzinger solve complementary halves of your problem**. Sundström et al. give you the best epistemic discipline and a useful top-level argument ontology; Peez and Scherzinger give you a concrete large-scale LLM measurement workflow and an example of how much human validation remains necessary. [1][2]

UNGA-DM should be treated as your **decision graph**, not as a replacement for the meeting corpus. Its principal advantage over standard UNDL voting exports is completeness of the decision sequence: amendments, separate votes, motions, failed measures and non-recorded decisions matter because a diplomat may be explaining opposition to *one paragraph or amendment* while ultimately voting for the final resolution. UNGA-DM explicitly captures those distinctions, whereas the UN Digital Library’s current downloadable General Assembly voting dataset covers individual member votes on **adopted resolutions that received a recorded vote** and explicitly excludes paragraph votes and failed drafts. The current UNDL release spans resolutions through 80/246 and contains 947,434 member-resolution entries. [3][13]

For session 79 specifically, however, the UNDL data are the practical current vote source because the official UNDL bulk dataset extends through the end of the main part of session 80, while the published UNGA-DM article/database description has a different update cycle. [13][4] Your own parsed records add the crucial textual layer that neither voting dataset supplies.

## Computational techniques and their suitability for public justifications

Your task is best understood as **information extraction plus argument attribution**, not ordinary document summarization. Argument mining is explicitly concerned with identifying claims, premises and inferential structures—i.e., not merely *what position* is expressed but *why* it is advanced. [14] Stance detection can identify favor/against/neutral positions, but stance alone is insufficient: “we abstained” is a position; “we abstained because operative paragraph 7 prejudges negotiations” contains a justification.

| Technique | Strengths | Weaknesses | Faithfulness risk | Suitability for session 79 |
|---|---|---|---|---|
| **Rule-based information extraction** | Extremely transparent; high precision for phrases such as “we voted against,” “we abstained,” “for these reasons,” document symbols, draft names and vote narration | Misses implicit/diplomatic formulations; brittle wording | **Very low** if output is extracted spans | **Excellent baseline and candidate generator** |
| **BM25 / lexical retrieval** | Strong on document symbols, rare resolution terminology, proper nouns and exact drafting language; cheap and reproducible | Weak on paraphrase | Low because it retrieves rather than generates | **Essential** |
| **Dense semantic retrieval** | Finds paraphrased discussion even when title/draft wording is absent; sentence embeddings are designed for efficient semantic similarity search. [15] | Can retrieve topically similar but resolution-irrelevant passages | Low–medium; errors are linkage errors | **Excellent when combined with metadata and BM25** |
| **Cross-encoder reranking** | Better precision on subtle query–passage relevance than independent embeddings | More compute; can still confuse adjacent resolutions | Low–medium | **Recommended on top ~50 candidates** |
| **Supervised relevance classifier** | Stable, reproducible, calibratable; can separate direct EOV from generic debate | Requires labeled data and representative negatives | Medium if used without evidence spans | **Very useful after a 500+ example gold set** |
| **Sequence labeling / span extraction** | Returns exact text; supports token-level evidence; ideal for identifying `POSITION`, `REASON`, `TARGET` spans | Annotation is more labor-intensive; long-range reasons can span paragraphs | **Very low** | **One of the strongest choices for a publishable evidence dataset** |
| **Stance detection** | Mature framing for support/oppose/neutral and demonstrated on UN diplomatic text; Peez–Scherzinger show LLM feasibility. [2] | Position is not justification; “neutral” can obscure reservations | Medium | Useful auxiliary task, not final output |
| **Argument mining** | Directly models claim/reason relations; conceptually aligned with “why did the delegation say it voted this way?” [14] | Diplomatic arguments are often implicit, distributed, or formulaic | Medium | **Promising**, especially after span retrieval |
| **Topic models / KeyATM / STM** | Discover recurring issue families and can build a justification taxonomy; KeyATM successfully structures UNGD material around seeded concepts. [6] | A topic is not a reason for a particular vote; poor case-level attribution | High if topic interpreted as motivation | Good for exploration/taxonomy, **not** final justification labels |
| **Weak supervision / distant supervision** | Cheaply creates training data from triggers, document-symbol links, vote phrases and proximity rules; useful when manual labels are scarce | Label functions encode biases and can systematically miss implicit cases | Medium | **Very good for bootstrapping**, never as test gold |
| **Contrastive retriever training** | Can learn that a true EOV passage should be closer to its resolution than hard negatives from the same agenda/meeting | Requires reliable positive links; errors in weak labels propagate | Low–medium | Excellent second-stage improvement if you accumulate labeled links |
| **LLM zero/few-shot structured extraction** | Handles long diplomatic syntax, implicit relations and multi-label categories; little training data required; demonstrated in current UNSC research. [2] | Can invent plausible reasons, overgeneralize, or use world knowledge | **High unless constrained** | **Recommended only with retrieval, citations and abstention** |
| **Retrieval-augmented generation** | Restricts context to source passages and makes provenance possible | Retrieval failure becomes generation failure; citations can still fail to support claims | Medium rather than low | **Recommended architecture**, but not sufficient safeguard by itself |
| **Causal inference linking speech and vote** | Useful downstream for asking whether stated arguments predict/change voting behavior | Public justifications may be strategic and often occur after voting; causal direction is therefore problematic | High if interpreted as “true motivation” | **Do not use for extraction**; reserve for later substantive research |
| **Human-in-the-loop coding** | Best way to adjudicate nuance, implicit references, summary records and multi-resolution meetings | Expensive and slower | **Lowest overall** when codebook is strong | **Necessary for gold data and edge cases** |

A particularly useful hybrid is **weakly supervised retrieval followed by human-validated span extraction**. For example, rules can generate likely positives whenever a country speech contains a matching draft symbol plus a vote phrase, while hard negatives can come from another state’s explanation, a speech under the same agenda item discussing a different draft, or a generic statement before adoption. A probabilistic weak-supervision framework can combine multiple noisy heuristic labeling functions rather than treating any single rule as ground truth; this is the logic behind systems such as Snorkel. [16]

Contrastive learning becomes attractive after this initial bootstrapping. A bi-encoder can be trained so that `(resolution/draft description, true justification passage)` pairs are close while passages from **the same agenda item and meeting but concerning another draft** are treated as hard negatives. Those hard negatives are particularly valuable because they resemble the actual ambiguity in your corpus much more closely than random paragraphs.

Topic modeling has a useful but narrower place. Jankin, Baturo and Dasandi use KeyATM [17] with dictionaries to recover 17 SDG topics plus a residual topic from General Debate speeches, demonstrating how prior substantive knowledge can stabilize topic discovery. [6] You could similarly use exploratory clustering/KeyATM to discover recurring reason families, but the resulting topics should help design your annotation taxonomy—not be labeled “country X’s motivation for vote Y.”

## Faithfulness safeguards for LLM-based extraction

The most important safeguard is to make **evidence the primary output and explanation the secondary output**. The raw data object should contain an exact passage first; any abstractive sentence should be treated as a derived interpretation.

Rashkin et al.’s **Attributable to Identified Sources (AIS)** framework defines attribution in precisely the useful way for your project: claims about the external world should be verifiable against an identified supplied source, and the paper provides a two-stage human annotation protocol for judging this. [8] FActScore similarly decomposes generated prose into atomic claims and scores the proportion supported by a reliable source. [9] These suggest a better success criterion than ROUGE or generic LLM “quality”: **what fraction of your extracted justification claims are fully supported by their cited paragraph(s)?**

Automatic verification should remain secondary to human evaluation. AttributionBench found that even a fine-tuned GPT-3.5 attribution classifier achieved only about 80% macro-F1 on binary attribution, with many errors involving nuanced source interpretation. [10] In other words, using a second LLM as a “fact checker” does not magically make the first LLM reliable.

The safeguards I would implement are:

1. **Retrieve first, generate second.** The model never receives the full UN corpus or permission to use background knowledge; it receives only resolution metadata and a short set of candidate passages.

2. **First-pass vote masking.** Do not initially tell the extractor that the country voted Yes/No/Abstain. Ask what position and justification, if any, are explicitly supported by the passage. Only a second consistency stage sees the official vote. This prevents the most dangerous form of leakage: inventing a reason that coheres with a known vote.

3. **Mandatory source spans.** Every reason must contain at least one `evidence_id`, with the exact span copied from the source. For verbatim records this can be described as a quotation; for your `form="summary"` material it must instead be labeled **“Secretariat summary of the delegation’s statement”**, because the wording is not a verbatim diplomatic quote.

4. **Extractive-before-abstractive output.** Store the exact evidence span and structured category. If you want readable prose, permit at most a short one-sentence paraphrase. The database should remain usable even if every abstractive sentence is discarded.

5. **Independent entailment check.** A verifier receives only `(claim, cited evidence)` and decides `entailed / partially supported / unsupported / contradictory`. Unsupported claims are removed rather than repaired creatively. Automatic attribution verification is imperfect, so this should be validated against humans rather than assumed correct. [10]

6. **Explicit abstention.** `NO_EXPLICIT_JUSTIFICATION_FOUND` is a valid and important outcome. Do not force the model to populate a reason. Conformal factuality research shows that uncertainty-aware systems can improve correctness by progressively backing off to less specific outputs; the broader principle is highly applicable here even if you implement a simpler calibrated threshold. [18]

7. **Confidence calibration.** Raw model “confidence” is not trustworthy by default; language-model probabilities are often poorly calibrated. [19] Estimate calibration empirically on your held-out set using reliability curves, Expected Calibration Error and Brier score, then report performance at different coverage thresholds—for example, “precision among the 65% of cases the system is willing to publish automatically.”

8. **No chain-of-thought requirement.** Do not ask the model for private step-by-step reasoning. It adds unverifiable text and is not your scientific object. Ask instead for a compact decision, category, evidence IDs and a one-sentence evidence-grounded rationale. That keeps the auditable object close to observable source material.

9. **Adversarial counterfactual tests.** Swap a nearby country’s statement into the context; replace a resolution with another under the same agenda item; hide the true evidence; insert an irrelevant passage with matching vocabulary; or deliberately provide a recorded vote that conflicts with the text. A faithful extractor should abstain or flag inconsistency rather than adapt its story.

10. **Model separation.** Prefer a different architecture or at least a separately prompted model for verification. Agreement between two identical prompts is not independent evidence of correctness.

A useful formal end-to-end metric is:

\[
\text{Faithful Justification Success}
=
I(\text{correct decision link})
\times
I(\text{correct country})
\times
I(\text{reason supported})
\times
I(\text{category correct})
\]

A case counts as successful only if **all four** conditions hold. This prevents excellent category F1 from hiding a bad resolution-to-speech linker.

For human faithfulness evaluation, report at least **citation precision** (share of cited spans that truly support the claim), **claim support** (share of claims fully supported), **citation completeness** (share of substantive claims that have evidence), and an AIS-style binary/graded attribution judgment. AIS and FActScore provide useful conceptual templates for those measures. [8][9]

## Recommended pipeline for your session-79 corpus

Your corpus is unusually well structured for this task because the hard PDF-to-speech segmentation has already been done. With only 53,633 paragraphs and 11,462 speech turns, brute-force semantic indexing is modest by current NLP standards: 53,633 768-dimensional float32 embeddings occupy only about 165 MB before index overhead. The challenging part is therefore **record linkage and epistemic discipline**, not scale.

```mermaid
flowchart TD
    A[UNGA-DM historical decisions<br/>UNDL session-79 votes] --> B[Decision graph]
    C[resolutions.jsonl<br/>drafts, agenda, adopting meetings] --> B
    D[speeches.jsonl<br/>meeting_paragraphs.jsonl] --> E[Candidate generation]

    B --> E
    E --> F[Hard links<br/>symbol + draft + meeting + agenda]
    E --> G[BM25 lexical retrieval]
    E --> H[Dense semantic retrieval]
    F --> I[Hybrid rank fusion]
    G --> I
    H --> I

    I --> J[Cross-encoder reranking]
    J --> K[Evidence relevance classifier<br/>vote hidden]
    K --> L[Extract POSITION / REASON / TARGET spans]
    L --> M[Justification category classifier / constrained LLM]
    M --> N[Independent entailment + citation verifier]
    N --> O{Supported?}
    O -->|Yes| P[Structured public-justification record]
    O -->|No / uncertain| Q[Abstain or human review]

    P --> R[Second-pass comparison<br/>with recorded vote]
    Q --> S[Gold-set adjudication / active learning]
```

I would make the **unit of analysis** `(country, decision)` rather than `(country, resolution)` whenever possible. A “decision” can be final passage, a separate paragraph, amendment or motion. UNGA-DM is valuable precisely because these are distinguishable events. [3] Where session-79 UNDL only gives final adopted-resolution votes, record that limitation explicitly rather than silently assuming that nearby explanations refer to final passage. The UNDL bulk dataset itself excludes paragraph votes and failed drafts. [13]

For each decision, candidate retrieval should proceed from strongest to weakest evidence.

**Deterministic links.** Give maximum weight to an exact resolution/draft symbol in the speech; then to statements in the adopting meeting immediately surrounding the recorded vote; then to exact draft/report symbols; then exact agenda/sub-item matches. Regex works extremely well for UN symbols because they are unusually distinctive identifiers.

**Procedural proximity.** In the adopting meeting, build a window around the vote narration—initially something like ±10 speech turns or ±15–20 paragraphs, then tune this empirically. “Explanation of vote before/after the vote” sections should receive a strong prior.

**Agenda-constrained retrieval.** Search only speeches under the same agenda item/body when possible. Your missing sub-item information means this filter should boost rather than hard-exclude unless the match is exact.

**Lexical retrieval.** BM25 over individual paragraphs and two- or three-paragraph windows. Query fields should include resolution title, draft symbol, report symbol, operative concepts and distinctive named entities.

**Dense retrieval.** Embed the query composed from the resolution title plus the most informative operative clauses/draft description and retrieve semantically similar paragraphs. Sentence-BERT-style bi-encoders are specifically designed to make large-scale sentence similarity search efficient through fixed embeddings and cosine similarity. [15]

**Hybrid fusion.** As a sensible starting point, retrieve `top_50` from BM25 and `top_50` from the dense index; combine with reciprocal-rank fusion using `k≈60`; then cross-encode the best 40–50 query/passage pairs and keep roughly 12–20 passages. These are **starting hyperparameters**, not literature-derived constants; tune them to maximize gold-passage Recall@k.

**Country filtering.** Prefer passages whose `affiliation` matches the voting country. `affiliation_extra` statements “on behalf of” a group need a separate flag: a country delivering a G77/EU/NAM statement may be communicating a group position that is not identical to its own explanation of vote.

**Temporal weighting.** Same-meeting statements get the largest prior. Committee discussion earlier in the session remains eligible, especially when an exact draft symbol occurs. A simple soft prior such as \(e^{-\Delta days/30}\) is a reasonable starting heuristic, but exact symbol matches should override temporal distance.

The first learned/LLM stage should classify candidate passages into something like:

- `DIRECT_EXPLANATION_OF_VOTE`
- `POSITION_WITH_EXPLICIT_REASON`
- `POSITION_WITHOUT_REASON`
- `GENERAL_RESOLUTION_DISCUSSION`
- `RELATED_AGENDA_CONTEXT`
- `NOT_RELEVANT`

The important distinction is between a **reason explicitly attached to a decision/position** and a generic statement about the underlying issue.

I would retain Sundström et al.’s four broad categories as the upper layer of your ontology because they have already been operationalized in UN voting discourse: factual/empirical, legal/normative concerning the alleged norm violation, legality/competence of proposed institutional action, and policy/consequence grounds. [1] For UNGA use, add a lower-level multi-label taxonomy rather than replacing those broad classes:

| Supercategory | Suggested UNGA sublabels | Example of what would qualify |
|---|---|---|
| **Factual / empirical** | disputed facts; changed circumstances; implementation status; empirical impact | “The premise that the mechanism has failed is unsupported…” |
| **Legal / normative** | Charter principle; international law; human rights norm; sovereignty; self-determination | “The provision is inconsistent with the principle of…” |
| **Institutional legality / competence / procedure** | mandate; competence; duplication; procedural fairness; inappropriate forum | “The Assembly is not the proper body to determine…” |
| **Policy / consequences** | effectiveness; humanitarian effects; negotiation incentives; security effects; feasibility | “The measure would undermine ongoing negotiations…” |
| **Textual / drafting** | imbalance; omitted language; objection to a paragraph; terminology; insufficient amendment | “We support the objective but cannot accept paragraph 8…” |
| **Process / consensus** | lack of consultation; consensus broken; timing; negotiation procedure | “The draft was introduced without adequate consultation…” |
| **Resources / implementation** | budget; administrative feasibility; reporting burden | “The mandate creates duplicative reporting requirements…” |
| **Qualified support / reservation** | supports objective despite concerns; votes Yes with reservations | “We voted in favour while dissociating from paragraph…” |
| **No explicit reason** | position stated but no attributable rationale | “Our delegation abstained.” |

These should be **multi-label**, because a single explanation may simultaneously invoke legal competence and policy consequences.

A first-pass LLM prompt should look approximately like this:

```text
SYSTEM
You are an information extractor for UN meeting records.

Your task is to recover ONLY reasons that the delegation publicly states
for its position on the specified decision.

Rules:
1. Use only the supplied evidence passages.
2. Do not infer geopolitical, strategic, economic, ideological, or hidden motives.
3. Do not assume the country's recorded vote.
4. A reason is valid only if the text explicitly connects it to the decision,
   draft, provision, support, opposition, abstention, reservation, or voting position.
5. Every extracted reason must cite one or more evidence_ids.
6. Copy a minimal supporting evidence span exactly.
7. If the evidence is insufficient, return NO_EXPLICIT_JUSTIFICATION_FOUND.
8. If record_form="summary", do not describe the evidence as a direct quotation
   by the diplomat; it is a Secretariat summary.
9. Return JSON only. Do not provide chain-of-thought.

INPUT
decision:
  symbol: ...
  draft_symbol: ...
  title: ...
  agenda: ...
country: ...
evidence:
  - evidence_id: ...
    record_form: verbatim|summary
    symbol: ...
    seq: ...
    paragraph_ids: [...]
    text: ...
```

A useful output schema is:

```json
{
  "decision_id": "A/RES/79/...",
  "country": "Example State",
  "link_status": "direct|probable|contextual|unlinked",
  "public_position": "support|oppose|abstain|reservation|unclear",
  "explicit_justification_found": true,
  "reasons": [
    {
      "supercategory": "policy_consequences",
      "subcategory": "negotiation_effect",
      "claim": "The delegation said the draft could undermine ongoing negotiations.",
      "evidence_ids": ["A_79_PV_47:seq_31:para_418"],
      "evidence_span": "…",
      "record_form": "verbatim",
      "target": "draft_as_whole"
    }
  ],
  "collective_statement": false,
  "coverage_warning": null
}
```

The second pass can then receive the official vote and ask only:

```text
Does the extracted public_position agree with the recorded vote?
Do not invent or revise a reason to make them agree.
Return CONSISTENT, INCONSISTENT, or NOT_COMPARABLE,
with the evidence_id supporting the textual position.
```

That separation is important enough to treat as an ablation experiment: compare extraction accuracy **with and without vote exposure**.

The verifier should then split each one-sentence claim into atomic propositions if necessary and test each against its cited source. FActScore’s atomic-support framing and AIS’s identified-source attribution criterion provide established models for this type of evaluation. [8][9]

A second diagram shows how I would structure validation:

```mermaid
flowchart LR
    A[Manual gold cases] --> B[Linking gold]
    A --> C[Evidence-span gold]
    A --> D[Category gold]

    B --> E[Recall@5 / @10 / @20<br/>MRR]
    C --> F[Span precision/recall/F1<br/>citation support]
    D --> G[Macro-F1 / per-class F1<br/>Krippendorff alpha]

    H[System output] --> I[Independent verifier]
    I --> J[AIS-style human attribution]
    J --> K[Supported-claim rate]
    K --> L[Selective risk vs coverage]

    E --> M[End-to-end faithful success]
    F --> M
    G --> M
    L --> M
```

For manual annotation, I would begin with a **100-case pilot**, double-coded, specifically to refine the codebook. Then create approximately **400 further cases**, leaving roughly 500 total. At least 200 total should be independently double-coded so that you can report Krippendorff’s α or an appropriate agreement statistic. Sample deliberately rather than uniformly: Yes votes will dominate naturally, so oversample No and Abstain cases, direct explanations, difficult same-agenda collisions, group statements, and both verbatim and summary records.

Your final test set should preserve the **natural prevalence** of difficult/no-justification cases even if the development set is artificially balanced. If you train a relevance model, split by **decision or resolution**, never randomly by paragraph: otherwise near-duplicate passages about the same resolution can leak between train and test.

Recommended evaluation metrics are:

- **Resolution/speech linking:** Recall@5, Recall@10, Recall@20, MRR and optionally nDCG. Optimize this stage primarily for recall.
- **Relevance classification:** per-class precision/recall/F1, macro-F1, and PR-AUC for rare `DIRECT_EXPLANATION_OF_VOTE`.
- **Evidence extraction:** exact-span and relaxed/token F1; evidence IoU; citation precision and citation recall.
- **Reason taxonomy:** micro- and macro-F1 because labels are multi-label; report each category separately.
- **Human coding quality:** Krippendorff’s α or Fleiss/Cohen agreement as appropriate.
- **Faithfulness:** AIS-style supported/not-supported judgment, percentage of atomic claims supported, citation completeness, contradiction rate.
- **Calibration:** Brier score, Expected Calibration Error, and **risk–coverage curves** showing accuracy/faithfulness after low-confidence cases are withheld.
- **End-to-end:** percentage of country–decision cases for which the system identifies the right decision, identifies a valid reason or correctly abstains, supplies supporting evidence, and assigns the correct category.

Adversarial evaluation should contain at least five recurring UN-specific traps: multiple resolutions under one agenda item; amendments versus final passage; a country discussing the resolution but not explaining its vote; a nearby other country providing a strong explanation; and a generic statement that semantically resembles the resolution. Add two corpus-specific traps: **summary-record paraphrase mistakenly presented as a direct quotation**, and **missing First Committee coverage mistakenly interpreted as “the country gave no reason.”** In the latter case your output should be `coverage_warning="relevant committee records incomplete"`, not `NO_REASON_GIVEN`.

## Implementation, reproducibility, and source-use constraints

A fully open-source implementation is straightforward. Use a relational layer such as DuckDB/SQLite/Parquet for the decision–document graph; regex plus spaCy for symbols and procedural triggers; BM25 through a lightweight search library or OpenSearch; `sentence-transformers` plus FAISS for dense retrieval; a Hugging Face cross-encoder for reranking; PyTorch/Transformers for any supervised span or relevance model; and scikit-learn for calibration and conventional metrics. Sentence-transformer architectures are well suited to the retrieval layer because they encode documents independently and permit efficient cosine-similarity search. [15]

At your present corpus size, a GPU is useful rather than necessary for the initial retrieval system. Sparse indexing and rule-based matching are trivial on ordinary hardware; embedding roughly 54,000 paragraphs is a small workload. A single modern GPU becomes useful if you fine-tune cross-encoders, sequence-labeling models or larger open-weight LLMs. The methodology should therefore be designed so that the core scientific result does not depend on access to an expensive proprietary model.

For reproducibility, freeze and archive the following with every output row: source corpus snapshot/date; UN document symbol; speech `seq`; `first_para`/`last_para`; page or paragraph locator; `form`; SHA-256 or equivalent source-text hash; retrieval query; sparse/dense/reranker scores; retrieval-index version; model name and exact revision; prompt version; decoding parameters; code commit; and taxonomy/codebook version. Proprietary API models can change, so a reproducibility study should ideally include at least one fixed open-weight model. Peez and Scherzinger explicitly highlight this trade-off: their locally run DeBERTa-v3 experiment used open weights and a fixed seed, while the proprietary GPT system cannot offer the same form of reproducibility. [2]

I would publish three data layers rather than one opaque “motivation” field:

| Layer | What is stored | Epistemic status |
|---|---|---|
| **Source** | Exact UN passage + document/paragraph identifiers + verbatim/summary flag | Direct documentary evidence |
| **Annotation** | Position, reason spans, reason categories, target provision, confidence | Human/model coding of observed text |
| **Derived paraphrase** | Optional short readable description of the stated reason | Abstractive interpretation; reproducible from source |

That structure means a researcher who distrusts your LLM can simply discard layer three and still use the source evidence and structured labels.

The current Dag Hammarskjöld Library terms are also relevant to implementation. The Library states that its own content, data and metadata may be used free of charge for **non-commercial use with acknowledgement**, but it separately says that web scraping or automated downloads from the UN Digital Library are not permitted without Library approval. [20] The Digital Library publishes formal XML, JSON and Python search interfaces, so your pipeline should prefer the official API, official downloadable voting datasets, or the corpus you already possess rather than creating a new scraper. [21] The official GA voting dataset itself is explicitly marked for non-commercial use with attribution. [13] If you intend to redistribute the parsed meeting-record text itself, rather than only document identifiers, annotations and short evidence excerpts, you should separately verify the applicable UN reuse terms for that specific material.

The newest related work provides an encouraging proof of concept for your methodological direction. Lundgren’s **UN Security Council Vetoes Dataset**, released on November 6, 2026, derives *stated reasons* directly from verbatim meeting records, uses AI research assistants to compile records, then conducts separate review passes and independent AI recoding; its validation achieved extremely high agreement on several structured fields. [12] It is not identical to your task—the veto universe is smaller and Security Council records are verbatim—but it demonstrates that **AI-assisted, source-linked coding of explicitly stated voting reasons has now become a concrete research workflow rather than merely a proposed technique**.

The methodological advance available to you is to make that workflow substantially stricter: **decision-aware retrieval, exact passage provenance, no hidden-motive inference, explicit distinction between verbatim and summary records, vote-blind first-pass extraction, calibrated abstention, and end-to-end human evaluation of attribution**. That combination is stronger for methodology A than either latent-position modeling, unconstrained text classification, or generic RAG alone.

## Sources

*Reconstructed Nov 2026. The original citation markers (`cite…turn…`) were broken and carried no reference list. Each marker was mapped to a source from what the surrounding text says it supports (markers sharing an ID share a source). † = best guess from context; ? = not identified. Check before citing.*

[1] Sundström, Lundgren & Klamberg — Debating Threats in the UNSC: A New Dataset on Explanations of Votes 1989–2019 (International Studies Perspectives 27(1), 2026). https://doi.org/10.1093/isp/ekaf010

[2] Peez & Scherzinger — P5 stance on UN sanctions in UNSC debates 1992–2023, measured with GPT-4o mini (working paper, Jan 2025; exact title not recovered, the plan dates it 2026). https://ecpr.eu/Events/Event/PaperDetails/81482

[3] Fjelstul, Hug & Kilby — Decision-Making in the United Nations General Assembly: A Comprehensive Database of Resolutions, Decisions, and Votes (UNGA-DM; Villanova School of Business WP #56, 2022). https://ideas.repec.org/p/vil/papers/56.html

[4] UNGA-DM database — codebook, CSV, SQL and API. https://unga-dm.unige.ch/

[5] Bailey, Strezhnev & Voeten — Estimating Dynamic State Preferences from United Nations Voting Data (Journal of Conflict Resolution 61(2), 2017). https://doi.org/10.1177/0022002715595700

[6] Jankin, Baturo & Dasandi — Words to Unite Nations: The Complete United Nations General Debate Corpus, 1946–present (Journal of Peace Research 62(4), 2025). https://doi.org/10.1177/00223433241275335

[7] Arias — The Textual Dynamics of International Policymaking (Journal of Peace Research 62(4), 2025). https://doi.org/10.1177/00223433241280152

[8] Rashkin et al. — Measuring Attribution in Natural Language Generation Models (AIS; Computational Linguistics 49(4), 2023). https://arxiv.org/abs/2112.12870

[9] Min et al. — FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation (EMNLP 2023). https://aclanthology.org/2023.emnlp-main.741

[10] Li, Yue, Liao & Sun — AttributionBench: How Hard is Automatic Attribution Evaluation? (Findings of ACL 2024). https://aclanthology.org/2024.findings-acl.886

[11] Sakamoto — UNSC threat conceptions, word embeddings over Council debates (International Studies Quarterly 67(3), 2023; title as given in the plan). https://doi.org/10.1093/isq/sqad067

[12] Lundgren — UNSC Vetoes Dataset (2026). https://magnuslundgren.org/

[13] UN Dag Hammarskjöld Library — United Nations General Assembly Voting Data (dataset). https://digitallibrary.un.org/record/4060887

[14] Lawrence & Reed — Argument Mining: A Survey (Computational Linguistics 45(4), 2019). https://aclanthology.org/J19-4006 †

[15] Reimers & Gurevych — Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks (EMNLP-IJCNLP 2019). https://aclanthology.org/D19-1410

[16] Ratner et al. — Snorkel: Rapid Training Data Creation with Weak Supervision (VLDB Journal 29, 2020). https://link.springer.com/article/10.1007/s00778-019-00552-1

[17] Eshima, Imai & Sasaki — Keyword-Assisted Topic Models (American Journal of Political Science, 2024). https://doi.org/10.1111/ajps.12779

[18] Mohri & Hashimoto — Language Models with Conformal Factuality Guarantees (ICML 2024). https://arxiv.org/abs/2402.10978

[19] A source on poor calibration of language-model probabilities — not identified; candidates: Kadavath et al., Language Models (Mostly) Know What They Know (arXiv 2207.05221, 2022); Jiang et al., How Can We Know When Language Models Know? (TACL 2021). ?

[20] UN Digital Library — terms of use (non-commercial reuse with attribution; scraping/automated download needs Library approval) (page not recovered). †

[21] UN Digital Library — search interfaces and export formats (XML, JSON, Python) (page not recovered). †
