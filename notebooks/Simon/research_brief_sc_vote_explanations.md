# Policy Pulse research brief: evidence-grounded UN vote explanations

## Bottom line

The proposed Policy Pulse design is unusually well matched to the structure of UN Security Council records. Open formal Security Council meetings have verbatim records; when a vote occurs, the result appears in that same official record; draft-resolution identifiers are explicitly announced by the President before voting; and post-vote statements are introduced procedurally rather than needing to be discovered by semantic search. That makes a largely deterministic document-alignment layer feasible, with machine learning restricted to the narrower problem of identifying which of a delegation’s own sentences explicitly state a reason for its vote. [1][2][3]

The strongest MVP architecture is therefore **not** a generic argument-mining system and not a span extractor. It is a high-precision pipeline: official-record parsing → procedural vote/draft alignment → speaker attribution → deterministic vote-position extraction and consistency check → **complete-sentence binary reason classifier** → calibrated threshold/abstention → verbatim display with source anchor. Span extraction is worth evaluating as an auxiliary model or later feature, but the research does not provide a strong reason to make it the primary output representation for a product whose contract is “show the delegation’s exact words, as complete sentences, with no generated text.” Research on argument detection shows both sentence-level and BIO/token approaches are viable; token-level evidence extraction can improve evidence localization in some tasks, but it adds boundary errors, annotation cost, and a new failure mode—removing context that changes the meaning of the quoted reason. [4][5][6]

The ≥95% precision target should be treated as a **selective-classification requirement**, not merely a model-selection metric. Threshold the calibrated positive score to reach at least 95% lower-bound precision on a strictly held-out human-labeled set, and allow the system to return no reason when confidence is insufficient. Selective-classification research explicitly formalizes this accuracy-versus-coverage trade-off, including one-sided methods designed for low false-positive regimes. [7][8]

## Diplomatic Pulse is not a comparable system

Diplomatic Pulse should be discarded as a methodological comparator for Policy Pulse. Its public description says it is a **specialized search engine aggregating official press releases from UN Member States**, supporting topic/date/country search, trend analytics and summary reports. Its open-source backend describes a scraping, indexing and storage system that crawls Ministry of Foreign Affairs websites using Scrapy/XPath extraction and indexes the resulting content in Elasticsearch. That is materially different from extracting explanations of Security Council votes from official verbatim meeting records and procedurally linking those explanations to a specific draft and recorded roll-call vote. [9][10]

There is one limited similarity: both products privilege official-source text rather than open-web synthesis. Diplomatic Pulse says it pools official Member-State press releases, and its backend is built around designated governmental sources. [9][11]

What is **unknown**, rather than disproved, is whether a newer private or unreleased component uses sentence-level classifiers, LLM-assisted annotation, stance detection or evidence extraction internally. A 2025 UN description says newer versions have “AI-enabled” advanced search and export formats, but it does not document a vote-explanation pipeline, roll-call verification, quote-only rationale extraction, or a no-generation guarantee. The published repository and product description provide no evidence of those features. [10][12]

So the defensible conclusion is: **confirmed difference in source corpus, product task and public architecture; unknown details of any newer ranking/search ML; no evidence of a genuinely comparable evidence-grounded UN vote-explanation extraction approach.** [9][10]

## Ranked evidence most useful for the product

| Rank | Primary/technical source | Main finding | Relevance to Policy Pulse | Limitation / caution | MVP implication |
|---|---|---|---|---|---|
| **A** | UN Security Council meeting-record and voting documentation [1][2] | Open formal meetings receive verbatim records; draft resolutions are voted on there; vote results appear in the meeting record; meeting records are the official voting source. | Establishes the document as a single authoritative provenance unit for speaker text, draft reference and recorded vote. | Not every procedural event is a vote on a draft resolution; amendments and procedural motions also appear. | Make the S/PV record the canonical source object and parse the meeting as an ordered event stream. |
| **A** | S/PV.9866, 24 Feb. 2025 [3] | A single meeting contains a procedural motion, amendments, the main draft S/2025/112, multiple roll calls, then statements after voting. | Concrete proof that “same meeting” does **not** mean one vote ↔ one draft. | One meeting can contain several vote objects before the final resolution vote. | Alignment must be event-local, not meeting-global. Track each motion/amendment/draft separately. |
| **A** | Security Council Rules, especially rules 36, 49–52 [13][14] | Amendments have an explicit voting order; verbatim records can subsequently receive corrections and are later considered approved. | Directly affects vote/draft linking and source versioning. | Records can be revised after initial publication. | Persist record version/hash and re-check provisional records until stabilized. |
| **A** | *Argument Detection in Student Essays under Resource Constraints* [4] | Directly compares sentence-level BERT classification with BIO token labeling for claim/premise detection. | Closest clean architectural precedent for your sentence-vs-span choice. | Different domain and labels; essays are not diplomatic explanations of vote. | Implement both as an ablation, but make sentence classification the simplest production baseline. |
| **A** | Alhindi & Ghosh, argument component segmentation [15] | Token-level BERT can segment claims/premises; multi-task token+sentence modeling performed best in their setting. | Supports a joint sentence/token model if boundary information later proves useful. | Student essays; improvement does not establish superiority for quote-only sentence output. | Test token supervision as auxiliary training rather than assuming spans should be shown. |
| **A** | ERASER benchmark, DeYoung et al. [6] | Separates task prediction from rationale/evidence selection and evaluates overlap and faithfulness of rationales. | Useful framework for evaluating whether extracted “reason” evidence corresponds to human rationale annotations. | “Rationale” can mean evidence used by a model, not necessarily an explicit stated reason in text. | Borrow evidence metrics, but define your label semantically as “explicit reason for this vote.” |
| **A** | Gangrade et al., selective classification [7] | Selective prediction trades coverage for error and specifically targets large accepted regions under very low class-wise error. | Direct fit for “publish only when precision is ≥95%.” | Theoretical target is error/risk, not your exact editorial definition of reason. | Use abstention and tune for positive predictive value, not maximum F1. |
| **A** | Guo et al., calibration [16] | Modern neural classifiers can be miscalibrated; temperature scaling is a simple effective post-hoc method. | Supports thresholding calibrated confidence rather than trusting raw softmax. | Calibration can drift under domain shift. | Fit calibration only on development data and re-check by year/topic/delegation slice. |
| **A–B** | Pangakis & Wolken, LLM-generated training labels [17] | Across 14 text-classification tasks, classifiers trained on GPT-4 surrogate labels were often comparable to those trained on human labels. | Supports using an LLM as an annotation accelerator/teacher. | Does not justify replacing human adjudication for a high-precision evidence product. | Let the LLM prelabel; humans verify all gold/dev/test labels and adjudicate ambiguity. |
| **A–B** | Snorkel / data programming [18] | Multiple noisy heuristic labeling functions can be combined and used to train discriminative models that generalize beyond rules. | Relevant if reason-indicative patterns (“because”, “therefore”, “we could not support…”) are used as weak labels. | Weak supervision can encode systematic blind spots and correlated errors. | Rules are best used for candidate enrichment or training assistance, not as the evaluation gold standard. |
| **A–B** | Hendrycks et al., OOD robustness [19] | Pretrained transformers are more robust than older architectures under several distribution shifts, but performance still drops; bigger is not always more robust and distillation can hurt. | Supports testing future years/topics/delegations as distribution shifts. | Benchmarks are not Security Council discourse. | Build temporal and topical OOD splits; do not select solely on random IID test performance. |
| **A–B** | Elangovan et al., data leakage [20] | Train/test overlap can substantially inflate NLP evaluation by rewarding memorization. | Security Council statements contain repeated diplomatic formulas, near-duplicate interventions and delegation-specific templates. | Their datasets are different tasks. | Split by meeting and preferably by time; keep all sentences from one intervention/meeting in one partition. |
| **B** | ModernBERT; DeBERTa-v3; MiniLM; ELECTRA [21][22][23][24] | ModernBERT updates encoder efficiency/long-context design; DeBERTa-v3 combines disentangled attention with replaced-token detection; MiniLM offers compact distilled encoders; ELECTRA introduced sample-efficient replaced-token detection. | Strong candidate families for a local classifier. | General benchmarks do not predict performance on this narrow label. | Benchmark task accuracy/precision and measured local latency rather than selecting by model reputation. |

For direct links/DOIs, the most useful research anchors are: DeYoung et al., *ERASER*, DOI [10.18653/v1/2020.acl-main.408](https://doi.org/10.18653/v1/2020.acl-main.408); Elangovan et al., leakage, DOI [10.18653/v1/2021.eacl-main.113](https://doi.org/10.18653/v1/2021.eacl-main.113); Pangakis & Wolken, LLM labels, DOI [10.18653/v1/2024.nlpcss-1.9](https://doi.org/10.18653/v1/2024.nlpcss-1.9); Hendrycks et al., OOD robustness, DOI [10.18653/v1/2020.acl-main.244](https://doi.org/10.18653/v1/2020.acl-main.244); Stammbach, token-level evidence selection, DOI [10.18653/v1/2021.fever-1.2](https://doi.org/10.18653/v1/2021.fever-1.2); DeBERTa-v3, [arXiv:2111.09543](https://arxiv.org/abs/2111.09543); ModernBERT, [arXiv:2412.13663](https://arxiv.org/abs/2412.13663). [6][20][17][19][5][22][21]

## Sentence classification versus span extraction

For this product, the most important distinction is that **the model’s prediction unit does not have to equal the displayed quotation unit**. A model can use token-level signals internally while the product still outputs only full original sentences. That separation is important because the user-facing requirement is provenance and faithful quotation, not maximally tight linguistic segmentation.

A full-sentence classifier asks: *Does this entire sentence explicitly give a reason for the delegation’s vote on the aligned draft?* This is close to established sentence-level argument-component classification and is very simple to annotate, train and audit. In the resource-constrained argument-detection study, the authors explicitly implemented both a sentence classifier and a BIO token classifier, then had to project BIO outputs back to sentence labels for comparable evaluation. That is a telling engineering point: if your downstream object is a sentence, token labeling introduces an extra reconstruction/projection step. [4]

BIO/span extraction instead asks where the reason begins and ends. Research on argument segmentation and evidence selection shows that token-level modeling can capture sub-sentence argumentative components and, in some evidence-selection settings, document/token-level extraction can outperform independent sentence selection. [15][5] This is a genuine advantage when one sentence contains both explanatory and non-explanatory material, or when a reason crosses sentence boundaries.

But those benefits are partly misaligned with Policy Pulse. Suppose a sentence is “We abstained because the text does not adequately address humanitarian access, although we welcome the sponsors’ consultations.” A span model may choose only “because the text does not adequately address humanitarian access.” That is linguistically clean, but the product would now be making an editorial decision about how much of the delegation’s sentence to reproduce. A full-sentence classifier avoids that product-level decontextualization while still identifying the correct evidence-bearing sentence. This is a **design inference**, not a result directly established by the cited studies. It follows from the quote-only product constraint combined with the known boundary sensitivity of span-level tasks. [15][6]

Span annotation is also more expensive and less reproducible. Sentence labels require one binary decision per sentence. BIO labels require annotators to agree on exact start/end boundaries, conjunctions, discourse markers, embedded clauses and whether contextual qualifiers belong inside the span. ERASER was created partly because rationale evaluation itself requires distinct overlap and faithfulness metrics, reflecting the fact that evidence localization is not the same task as deciding a class label. [6]

Compute is unlikely to decide the issue. For the same encoder, sentence classification adds a small classification head, while BIO labeling adds token-level logits; both are lightweight relative to the encoder. Span extraction can incur more decoding and bookkeeping, but on Security Council volumes the practical latency difference is likely small compared with document parsing and encoder inference. That claim is an engineering expectation rather than something directly demonstrated in the cited UN-specific literature.

A useful compromise is **joint or auxiliary span supervision**. Alhindi and Ghosh found that a BERT-based multi-task system combining token- and sentence-level objectives performed best on their argument segmentation dataset. [15] For Policy Pulse, that suggests an ablation in which the displayed label remains sentence-level but an auxiliary BIO head learns where the reason-bearing clause lies. If that boosts sentence precision or OOD robustness without increasing annotation cost too much, keep it; otherwise remove it.

The pragmatic ablation should compare the same train/dev/test split across: **sentence-only binary classifier; BIO token classifier projected to sentence labels; start/end span extractor projected to sentence labels; joint sentence+BIO model**. Evaluate all four on the *actual product decision*: sentence-level positive precision, recall at the selected ≥95% precision threshold, coverage, false-positive types, calibration, latency, and cross-topic/cross-year robustness. For span systems additionally score exact match, token F1 and “reason contained in sentence” accuracy, but do not let better token F1 override worse sentence-level publishing precision. The precedent for separately evaluating evidence alignment and task accuracy comes directly from ERASER. [6]

## Procedural alignment: strong foundation, but not literally one-to-one

The key product assumption—“link statements to drafts through fixed voting procedure rather than search”—is sound **if implemented as ordered procedural parsing, not as a one-draft-per-meeting shortcut**. The UN documentation confirms that draft resolutions are voted upon in formal meetings and that voting outcomes appear in the meeting record. [1][2]

S/PV.9866 is an excellent stress case. The meeting first contains a procedural proposal to adjourn, then proposed amendments with their own roll calls, then the main draft S/2025/112, followed by the roll call that adopts it as resolution 2774 (2025), followed by post-vote statements. [3] This means Policy Pulse should parse an event sequence such as `motion → vote`, `amendment → vote`, `amendment → vote`, `draft → vote → outcome → post-vote speaker block`. A nearby sentence mentioning “the resolution” is not sufficient on its own.

The provisional rules explicitly contemplate multiple amendments and prescribe the order in which amendments are voted, confirming that several related vote objects can occur around one underlying draft. [13] 2026 records also show meetings where more than one separate draft is before the Council and is voted on sequentially, so the same meeting can contain genuinely different draft-resolution vote events. [25][26]

Pre-vote versus post-vote explanation is another important pitfall. Security Council practice includes statements made before voting as explanations of vote and statements after voting. Historical Repertoire materials explicitly distinguish explanations before and after the vote. [27][28] Therefore, an MVP restricted to “statements after the voting” will have high procedural clarity but incomplete recall. If you later include pre-vote explanations, the model and rules must distinguish actual declared intended vote (“we will abstain”) from advocacy, negotiation positions, amendment explanations, and conditional statements.

The deterministic vote-position rule is especially valuable here. The model that selects reasons should not need to infer whether “we could not support the text” corresponds to an abstention or a no vote; that can be handled separately by explicit phrase rules and then checked against the recorded roll call. The recorded vote is official source data. [2] Keeping the reason classifier blind to that label is a good leakage-control choice because otherwise it may learn vote-specific lexical shortcuts and make “reason identification” partly a disguised vote-prediction task. The broader NLP leakage literature shows that overlap or shortcut information can inflate evaluation substantially. [20]

Official record revisions are operationally important. Under Security Council rules, participants can request corrections to verbatim records within the prescribed period, and corrected/no-correction records later become approved. S/2024/507 itself illustrates that official UN documents can also be technically reissued; it was reissued on 29 January 2025. [14][29] Policy Pulse should therefore store at least the UN document symbol, publication/retrieval timestamp, source URL, document hash/version and quoted offsets. If a source changes, regenerate the extracted sentence and provenance pointer rather than silently retaining stale text.

One more source-level pitfall: the UN’s downloadable Security Council voting dataset is very useful for adopted resolutions, but its own metadata states that votes on paragraphs and failed draft resolutions are not included. [30] It should therefore be a validation/enrichment source, not the sole vote database. The meeting record remains necessary for vetoed/failed drafts, amendments and procedural votes.

## Model, annotation and evaluation design

For the base encoder, both DeBERTa-v3-base and ModernBERT-base are defensible. DeBERTa-v3 changes DeBERTa pretraining to ELECTRA-style replaced-token detection and is a strong general NLU encoder; Microsoft’s model documentation lists the base checkpoint at about 183M total parameters, with a large embedding component due to its vocabulary. [22][31] ModernBERT-base is approximately 149M parameters, supports substantially longer context, and was designed as a modern Pareto-efficient encoder for classification and retrieval workloads. [21][32]

But the model shortlist should be wider than those two. MiniLM provides a much smaller distilled encoder family—Microsoft’s 12-layer 384-hidden model is around 33M parameters—and ELECTRA-style small encoders are also credible efficiency baselines. [23][33][24] Because the production input is likely one sentence plus modest local context rather than thousands of tokens, ModernBERT’s long-context advantage may not matter. The correct selection criterion is therefore **cheapest measured local inference that meets the held-out precision requirement**, exactly as proposed.

The classifier should probably see the candidate sentence plus a small amount of **textual context**—for example the previous and next sentence or the whole intervention truncated to a modest window—but not the vote label. This is a hypothesis to test. Argument-mining work repeatedly shows that context and discourse role can help distinguish claims from premises, but the optimal context for UN vote explanations has not been established. [34][15] A context-free sentence such as “That is why we could not support the text” is nearly impossible to label semantically without the previous sentence, so a purely isolated-sentence setup could artificially cap recall.

The annotation definition should be narrower than generic “argument/premise.” A positive sentence should **explicitly provide a reason causally or justificatorily connected to the delegation’s own vote on the aligned draft**. Mere policy positions, accusations, praise for sponsors, descriptions of the resolution, or reasons why the resolution is good/bad should be positive only when the text itself connects them to the delegation’s voting choice. This distinction is essential because standard argument-mining corpora label argumentative components without requiring that the premise explain one specific institutional action. The ECHR and essay argument-mining corpora are evidence that encoder classification works on premises/claims, not that their label ontology transfers directly. [35][15]

Using an LLM once as an annotation assistant is supported by recent evidence, but only as a productivity technique. Pangakis and Wolken found LLM-generated training labels could train classifiers comparably to human-generated labels across a set of social-science classification tasks. [17] Other studies have likewise found that LLMs can approach trained annotators in some complex labeling settings, while comparisons of human and synthetic annotation often show that human-labeled data remains as good or better. [36][37] The conservative design is therefore: LLM proposes labels and highlights difficult examples; humans verify them; all dev/test data is independently human-annotated and adjudicated; the LLM never sees or generates displayed output.

Rules can safely do more than they would in a generic NLP system. Weak-supervision research shows that precise but incomplete heuristics can be valuable sources of labels or candidate selection. [18] Here, high-precision cues such as explicit causal constructions around the delegation’s vote can be used for annotation sampling or a weak baseline. But the final held-out test set must not be built from those same rules, or the evaluation will reward rule-like examples and miss semantically different reasons.

For class imbalance, optimize and report the metric that matches the product: **positive-class precision**. Macro-F1 or accuracy can conceal unacceptable false positives when reason sentences are rare. Use precision-recall curves rather than ROC alone, bootstrap confidence intervals for precision, and report coverage at the chosen publishing threshold. The target should be something like “lower 95% confidence bound on positive precision ≥ .95,” not merely an observed point estimate of .95.

Calibrate scores on a development set. Guo et al. found that neural-network confidence can be badly calibrated and that temperature scaling is a strong, simple post-hoc fix. [16] Then choose a threshold to satisfy the precision constraint and abstain below it. This is exactly the regime selective-classification methods are designed for. [7] Recalibration should be monitored under temporal/domain shift because calibration learned on one distribution is not guaranteed to hold on another.

Evaluation leakage is the highest methodological risk after procedural alignment. Do **not** randomly split individual sentences. Diplomatic interventions use recurring formulas; the same delegation may repeat near-identical language across meetings; and multiple sentences within one intervention share context. NLP research demonstrates that train/test overlap can materially inflate apparent generalization. [20] At minimum, group by meeting. Better still, keep all statements from a meeting together and create a **temporal held-out block**, for example train on early 2025, develop on later 2025, and reserve 2026 for a final temporal/OOD test. Pretrained transformers tend to be more robust than older models under distribution shift, but they still deteriorate, and larger models are not automatically more robust. [19]

The most informative robustness slices are likely to be by delegation, agenda/topic, vote type, pre- versus post-vote position, sentence length, explicit versus implicit causal marker, and positive sentence that depends on preceding context. A particularly strong test is **leave-some-delegations-out**: if precision collapses, the model is learning delegation-specific phrasing rather than the semantic relation “sentence states a reason for this vote.”

## Recommended MVP

The MVP should treat the official record as structured procedural data first and NLP data second. Parse each S/PV record into speaker turns and ordered Council events; create a distinct vote object for every procedural motion, amendment and draft; attach the immediately governed pre/post-vote speaker regions to that object; resolve only Council-member interventions as eligible vote explanations; then verify any explicit voting-position phrase against the roll call. This approach is consistent with UN documentation and avoids unnecessary semantic matching. [1][13][3]

For reason extraction, start with **complete-sentence binary classification**, preferably with a small adjacent-context window. Fine-tune DeBERTa-v3-base, ModernBERT-base and at least one substantially cheaper encoder such as MiniLM; include a simple lexical/rule baseline. Calibrate the resulting models and select the cheapest configuration whose selectively published positives reach the required precision on a genuinely held-out, human-adjudicated set. [22][21][23][16][7]

Run the span-based comparison as an explicit ablation rather than an architectural assumption. Annotate spans on a representative subset, train BIO and joint sentence+BIO variants, and compare them on **sentence-level publishing precision and coverage**, plus token-level overlap metrics. The research establishes that token labeling can be useful and that multi-task token/sentence models can outperform single-level models in argument segmentation, but it does not establish that span extraction is superior for a verbatim, sentence-preserving evidence product. [15][4]

The likely outcome—this is a hypothesis to be tested—is that sentence classification will win the MVP trade-off: easier annotation, simpler calibration, less boundary noise, less risk of decontextualized quotations, and output already matching the product contract. A joint span head may still improve the underlying representation or serve an internal explanation/debugging function. Span-only output becomes compelling only if error analysis shows that a large fraction of sentences contain mixed reason/non-reason clauses and that whole-sentence inclusion creates materially misleading evidence.

The most important acceptance test is therefore not “best F1.” It is: **on unseen meetings and preferably an unseen time period, can the system publish complete verbatim reason sentences with ≥95% precision, while every displayed item is deterministically tied to one vote event and one official record version, and can it abstain cleanly when it cannot?** Selective prediction, calibrated scores, strict grouped/temporal splits and procedural validation together provide much stronger support for that goal than a more elaborate extraction architecture by itself. [7][16][20][19]

## Sources

[1] United Nations Dag Hammarskjöld Library — UN Security Council Documentation: Meeting Records. https://research.un.org/en/docs/sc/meetings

[2] United Nations Dag Hammarskjöld Library — UN Security Council Documentation: Voting Information. https://research.un.org/en/docs/sc/voting

[3] UN Security Council — S/PV.9866, 9866th meeting, 24 February 2025. https://digitallibrary.un.org/record/4077297/files/S_PV.9866-EN.pdf

[4] Argument Detection in Student Essays under Resource Constraints (2023). https://aclanthology.org/2023.argmining-1.7.pdf

[5] Evidence Selection as a Token-Level Prediction Task (2021). https://aclanthology.org/2021.fever-1.2

[6] DeYoung et al. — ERASER: A Benchmark to Evaluate Rationalized NLP Models (ACL 2020). https://aclanthology.org/2020.acl-main.408

[7] Gangrade et al. — Selective Classification via One-Sided Prediction (AISTATS 2021). https://proceedings.mlr.press/v130/gangrade21a.html

[8] Pugnana et al. — AUC-based Selective Classification (2023). https://proceedings.mlr.press/v206/pugnana23a/pugnana23a.pdf

[9] Diplomatic Pulse — About. https://diplomaticpulse.org/en/about

[10] Qatar Computing Research Institute — DiplomaticPulse (GitHub repository). https://github.com/qcri/DiplomaticPulse

[11] QCRI develops search engine to access official statements of UN member states - Gulf Times. https://www.gulf-times.com/story/710614/qcri-develops-search-engine-to-access-official-statements-of-un-member-states

[12] “Diplomatic Pulse” – The Search Engine for Diplomats | 联合国. https://www.un.org/zh/node/237072

[13] UN Security Council — Provisional Rules of Procedure. https://main.un.org/securitycouncil/en/content/provisional-rules-procedure-0

[14] UN Security Council — Provisional Rules of Procedure, Chapter IX (Records). https://main.un.org/securitycouncil/en/content/rop/chapter-9

[15] Alhindi and Ghosh — “Sharks are not the threat humans are”: Argument Component Segmentation in School Student Essays (2021). https://aclanthology.org/2021.bea-1.22

[16] Guo et al. — On Calibration of Modern Neural Networks (ICML 2017). https://proceedings.mlr.press/v70/guo17a

[17] Pangakis and Wolken — Knowledge Distillation in Automated Annotation: Supervised Text Classification with LLM-Generated Training Labels (2024). https://aclanthology.org/2024.nlpcss-1.9

[18] Ratner et al. — Snorkel: Rapid Training Data Creation with Weak Supervision (VLDB Journal). https://link.springer.com/article/10.1007/s00778-019-00552-1

[19] Hendrycks et al. — Pretrained Transformers Improve Out-of-Distribution Robustness (ACL 2020). https://aclanthology.org/2020.acl-main.244

[20] Elangovan et al. — Memorization vs. Generalization: Quantifying Data Leakage in NLP Performance Evaluation (EACL 2021). https://aclanthology.org/2021.eacl-main.113

[21] Warner et al. — Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT). https://arxiv.org/abs/2412.13663

[22] He, Gao and Chen — DeBERTaV3: Improving DeBERTa Using ELECTRA-Style Pre-Training. https://arxiv.org/abs/2111.09543

[23] Wang et al. — MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers (NeurIPS 2020). https://proceedings.neurips.cc/paper_files/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html

[24] Clark et al. — ELECTRA: Pre-Training Text Encoders as Discriminators Rather Than Generators. https://research.google/pubs/electra-pre-training-text-encoders-as-discriminators-rather-than-generators

[25] The situation in the Middle East - Security Council, 10119th meeting — UN Transcripts. https://transcripts.un.org/en/sc/10119

[26] Western Sahara - Security Council, 10259th meeting — UN Transcripts. https://transcripts.un.org/en/sc/10259

[27] Part V. Conduct of business (rules 27-36) 7. https://main.un.org/securitycouncil/sites/default/files/en/sc/repertoire/75-80/75-80_01.pdf

[28] Part V. Conduct of business (rules 27-36) 9. https://main.un.org/securitycouncil/sites/default/files/en/sc/repertoire/72-74/72-74_01.pdf

[29] UN Security Council — Note by the President (2024, revision PDF). https://main.un.org/securitycouncil/sites/default/files/2025/Note%20507_2024_Rev.pdf

[30] United Nations Dag Hammarskjöld Library — Security Council Voting Data. https://digitallibrary.un.org/record/4055387

[31] README.md · microsoft/deberta-v3-base at e68dde0f55cabac54a8a580627ef1fb9b8d295c3. https://huggingface.co/microsoft/deberta-v3-base/blob/e68dde0f55cabac54a8a580627ef1fb9b8d295c3/README.md

[32] Finally, a Replacement for BERT: Introducing ModernBERT. https://huggingface.co/blog/modernbert

[33] microsoft/MiniLM-L12-H384-uncased · Hugging Face. https://huggingface.co/microsoft/MiniLM-L12-H384-uncased

[34] Incorporating Zoning Information into Argument Mining from Biomedical Literature (2022). https://aclanthology.org/2022.lrec-1.663

[35] ECHR: Legal Corpus for Argument Mining (2020). https://aclanthology.org/2020.argmining-1.8

[36] Cross-Document Event Coreference Resolution: Instruct Humans or Instruct GPT? (2023). https://aclanthology.org/2023.conll-1.38

[37] The Parrot Dilemma: Human-Labeled vs. LLM-Augmented Data in Classification Tasks (2024). https://aclanthology.org/2024.eacl-short.17
