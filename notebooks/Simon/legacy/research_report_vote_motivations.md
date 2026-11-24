# Inferring Member-State Motivations from UN General Assembly and Security Council Votes and Meeting Records

> **Legacy (Nov 2026).** Broad research report on inferring motives from votes and records (ideal points, text scaling, aid/causal studies, RAG). Background only; the plan deliberately shows stated reasons, not motives. Current plan: `../vote_rationale_decisions.md`.

## Executive summary

Inferring **why** a state voted “yes,” “abstain,” or “no” in the United Nations General Assembly (UNGA) or Security Council (UNSC) is fundamentally a **latent-variable problem**, not a straightforward classification problem. The vote is observed; the motivation is not. Official meeting records sometimes contain explicit explanations of vote, but those statements are themselves diplomatic acts: they can provide sincere justification, bargaining signals, legal framing, coalition messaging, or post-hoc rationalization. The strongest research design therefore distinguishes at least four objects: **the observed vote**, **the stated rationale**, **the inferred policy preference**, and **the hypothesized causal motivation**. Treating these as interchangeable would overstate what the evidence can establish. Research on political text analysis likewise stresses that automated methods require application-specific validation and cannot substitute for close reading. [1][2][3]

The evidentiary base is unusually rich. The UN Digital Library provides voting records for adopted General Assembly and Security Council resolutions from 1946 onward; official meeting records link voting results to speeches, sponsors, and explanations of vote. General Assembly records may be verbatim or summary records depending on the body, while General Assembly plenary and Security Council proceedings use official verbatim records (“PV” documents). The UN’s Verbatim Reporting Service produces edited official records simultaneously in the six official UN languages—Arabic, Chinese, English, French, Russian and Spanish—using speeches, recordings, translation, editing and fact-checking. [4][1][5]

For the UNGA, the most analytically complete voting source is no longer merely the official final-resolution roll-call dataset. The **UNGA-DM database** reconstructs the decision process around resolutions, including amendments, motions, separate paragraph votes, failed proposals, consensus decisions and final passage, with explicit identifiers linking decisions to meeting records and page numbers. This is important because contentious amendments and separate votes often reveal preferences that disappear in consensual or overwhelmingly adopted final texts. [6][7] For the UNSC, the UN Peace & Security Data Hub supplies adopted-resolution voting data from 1946 and a more detailed draft-resolution voting dataset from 1992 onward, with agenda items, outcomes and links to meeting records; its veto dataset also covers vetoes on draft resolutions, amendments, paragraphs and procedural questions. [8][9]

The state of the art in substantive UN voting research has evolved from dyadic vote-agreement scores toward **dynamic ideal-point models**, text-derived policy positions, structural political-economy models, causal designs, and multiplex/network approaches. Bailey, Strezhnev and Voeten’s dynamic ordinal model estimates time-varying state preferences from UNGA votes while using agenda information to improve comparability over time. UN speech research complements this by measuring preferences from diplomatic language using approaches such as Wordscores and by jointly studying textual affinity and voting networks. [10][11][12][13] Political-economy studies show that aid, IMF treatment, Security Council membership and voting can be statistically related, but such findings should be treated as evidence about incentives or influence channels rather than proof of the motives behind any individual vote. [14][15][16]

For an operational system, the recommended architecture is **hybrid and evidence-traceable**: build a structured vote–document graph; isolate speaker-level vote explanations and nearby debate; classify issue and stance; extract claims, premises and referenced actors; generate country–resolution embeddings; join geopolitical, economic and institutional covariates; estimate vote probabilities and latent preferences; and only then produce an “inferred motivation” output with calibrated uncertainty and quotations or document spans supporting each inference. Retrieval-augmented generation is useful as an interpretation layer because it can ground synthesis in an indexed documentary corpus, but it should not replace the statistical layer or become the sole source of causal attribution. [17][18][19][3]

The highest-priority experiments are therefore: **(i)** build a gold-standard corpus of explicit UN explanations of vote and validate stance/rationale extraction; **(ii)** compare vote-only, text-only and fused text-plus-covariate models under out-of-time and out-of-country validation; **(iii)** test whether amendment-level UNGA data materially improves motivation inference over final votes alone; **(iv)** separate “stated rationale prediction” from “vote prediction”; and **(v)** conduct targeted causal studies only where identification strategies exist. Active learning should be used to expand scarce rationale labels efficiently rather than attempting to hand-annotate the full corpus. [6][20][3]

## Scope, assumptions and research questions

### Explicit assumptions

Because the requested scope leaves several design choices unspecified, this report assumes the following. These are recommendations rather than facts about the intended project.

| Dimension | Working assumption | Recommended alternative or sensitivity test |
|---|---|---|
| Languages | Begin with English official records for model development; preserve links to all six official-language versions | Validate on at least two additional UN languages; eventually train multilingual models using XLM-R or equivalent multilingual encoders. Official verbatim records exist in six UN languages. [5][19] |
| Time range | UNGA: 1946–present where data permit; UNSC: 1946–present for adopted resolutions, with especially rich draft-resolution data from 1992 | Run separate historical regimes: early Cold War, late Cold War, post-Cold War, post-2014 and recent years to test non-stationarity. [4][8] |
| Unit of analysis | State × decision, where “decision” may be amendment, paragraph, motion or final passage | Aggregate to resolution only for secondary analyses; amendment-level data should be retained where available. [6] |
| Target concept | Infer a probability distribution over motivation categories, not a single definitive “true motive” | Maintain separate labels for stated rationale, inferred preference, strategic incentive and causal mechanism |
| Vote coding | Yes / Abstain / No as primary classes; non-participation, absence and consensus treated separately | Avoid collapsing absence into abstention because the institutional meanings differ. Official UN data distinguish yes, no, abstention and non-participation/no vote. [1][21] |
| Text window | Speaker intervention explicitly explaining a vote, plus relevant pre-vote/post-vote debate and resolution text | Compare narrow sentence-window retrieval against meeting-level context |
| Causal claims | Restricted to research designs with defensible identification | Most outputs should be labeled descriptive, predictive or abductive rather than causal |
| Data-use purpose | Academic/policy research, non-commercial unless permissions are obtained | UN Digital Library terms allow free non-commercial use with attribution and prohibit automated scraping without approval. [22] |

The institutional context matters. Every UNGA member has one vote, and important General Assembly questions require a two-thirds majority of members present and voting. In the Security Council, procedural decisions require nine affirmative votes, while substantive decisions require nine affirmative votes including the permanent members’ concurrence; in practice, a negative vote by a permanent member blocks a substantive draft. These rules create very different strategic environments: an abstention by a permanent UNSC member can permit adoption, while a “no” by that member can veto; an UNGA abstention has no equivalent veto effect. [23][24][25]

The core research questions should therefore be:

- **Measurement:** How accurately can a system distinguish a state’s *stated explanation* from the underlying policy preference implied by its vote, speech and prior behavior?
- **Prediction:** How much incremental predictive value do meeting records add over historical voting, ideal points, alliances, aid, trade, region and regime characteristics?
- **Mechanism:** When do textual explanations indicate legal principle, substantive policy preference, coalition solidarity, domestic politics, procedural objection, bargaining, external pressure, reputational concern or strategic ambiguity?
- **Abstention:** Is abstention better modeled as a midpoint between yes and no, a separate strategic category, or a mixture of distinct motives?
- **Institutional heterogeneity:** Do UNGA and UNSC motivations require distinct models because their voting rules, stakes and agenda-setting processes differ?
- **Temporal dynamics:** How stable are motivation categories and their linguistic markers across historical periods and changes in government?
- **Causal inference:** Where can exogenous shocks, institutional rotations, elections to the Security Council or other quasi-experimental variation identify external influence rather than mere association?

These questions follow a broad methodological lesson from political text analysis: the substantive concept must be defined before selecting an algorithm, and every automated measure should be validated against human interpretation and alternative evidence. [3]

## State of the art on UN voting behavior and inferred motivation

### From voting similarity to latent preferences

Traditional quantitative research often represented foreign-policy affinity through pairwise voting agreement. Later work argued that raw similarity can confound genuine preference changes with changes in what appears on the UN agenda. Bailey, Strezhnev and Voeten therefore developed a dynamic ordinal spatial model that estimates state ideal points across time and uses agenda content to make the scale more comparable historically. Their resulting dimension is interpreted as orientation toward the US-led liberal order, making the model useful as a baseline latent-preference feature rather than a literal measure of motivation. [10]

The contemporary UNGA data landscape has improved substantially. UNGA-DM links the full resolution-related decision sequence—amendments, motions, separate votes and final passage—and records both adopted and failed proposals. Its authors argue that pre-final decisions can be more contentious and therefore analytically informative. This is highly relevant for motivation inference: a country may vote for a final resolution after unsuccessfully opposing a particular paragraph, and a final-vote-only dataset could wrongly imply unqualified support. [6]

The Voeten/Bailey/Strezhnev ideal-point dataset remains a useful derived source. Its current documentation distinguishes estimates based on final-passage votes from estimates using all votes, and explicitly cautions that issue-heavy years can change the effective dimensional structure of voting. That warning reinforces the need for issue-conditioned or multidimensional models rather than treating one global ideology axis as a universal explanation of every vote. [26]

### Text as a second measurement channel

UN General Debate research established a second major approach: infer policy preferences from what governments say rather than only how they vote. Baturo, Dasandi and Mikhaylov introduced the UN General Debate Corpus and demonstrated how text-analytic methods could recover policy dimensions from thousands of country statements. The expanded corpus now covers the post-1945 period and more than 10,000 speeches, while explicitly describing speeches as public representations of foreign-policy preferences and priorities rather than unfiltered access to governments’ internal beliefs. [12][27][2]

Wordscores is a prominent supervised text-scaling approach. It estimates positions of “virgin” texts relative to reference texts whose policy positions are known or stipulated. It was originally designed for political documents and includes uncertainty estimates; UN applications have anchored countries relative to reference actors such as the EU, United States and Russia. [11][28] Mitra’s analysis of 7,533 UNGA statements from 1975–2018 similarly used Wordscores to construct alignment measures and then related speech positions to bilateral aid using panel regressions and a synthetic-control case study. [29]

For the proposed project, the crucial advance is to **combine vote-based and text-based measurement rather than choose between them**. Research using multilayer networks has already combined UN votes and speeches to identify preference-affinity blocs, illustrating that the two channels contain overlapping but non-identical information. [13]

### Strategic influence and political economy

A separate literature examines strategic incentives that may shape votes. Kuziemko and Werker found that temporary UNSC membership was associated with substantially higher US and UN aid, especially in diplomatically important periods, interpreting the timing as consistent with influence or vote trading. Dreher, Sturm and Vreeland found temporary UNSC membership associated with IMF-program participation and softer conditionality, again interpreting the pattern as evidence that powerful states can use influence in one international institution to gain leverage in another. [14][15][30]

UNGA research likewise examines aid and influence. Carter and Stone’s strategic model distinguishes underlying voting preferences, vulnerability to influence and credibility of aid linkage, while other studies find associations between US aid and UNGA voting alignment. These studies are valuable because they conceptualize motivation as **multiple latent processes**, not a one-dimensional ideology score. [16][31]

However, the correct inference is not “aid caused this vote” whenever aid and voting correlate. Aid can be allocated to allies because they already share preferences; governments can anticipate rewards; both voting and aid can respond to a third geopolitical shock; and selection into strategically important positions can matter. Accordingly, causal motivation should be inferred only where a design addresses such confounding, as attempted through structural models, instrumental variables, natural shocks, fixed effects or synthetic controls. [16][32][29]

### Comparative methods table

| Method family | What it estimates | Strength for motivation research | Main weakness | Best use |
|---|---|---|---|---|
| Vote agreement / affinity | Pairwise behavioral similarity | Simple, interpretable, scalable | Sensitive to agenda composition and near-unanimous votes | Baseline geopolitical alignment |
| Dynamic ideal points | Latent state preference over time | Handles temporal preference shifts and vote ordering | A low-dimensional latent axis is not a literal motivation | Strong structured baseline; temporal feature. [10] |
| Wordscores / text scaling | Position relative to reference texts | Gives independent text-derived preference signal | Depends heavily on anchors and vocabulary stability | Compare expressed preferences with voting. [11][28] |
| Topic models / STM | Latent issue prevalence and content | Useful for issue-conditioned motives and covariates | Topics require interpretation and can be unstable | Discover issue families and rhetorical framing. [33] |
| Supervised vote classification | \(P(\text{yes, abstain, no} \mid X)\) | Measures predictive contribution of text and covariates | High accuracy does not establish motivation | Ablation studies and forecasting |
| Stance detection | Position toward resolution, actor or proposition | Closer to the semantic target than sentiment | Requires explicit target definition | Sentence/speaker-level position extraction. Stance is distinct from sentiment. [34][35] |
| Argument mining | Claims, premises, support/attack relations | Directly models reasons and justifications | Annotation-intensive; domain transfer risk | Extract “because” structures and legal/political arguments. [18] |
| Structural/causal models | Influence mechanisms or treatment effects | Can distinguish preference from inducement under assumptions | Identification assumptions are demanding | Aid, sanctions, council membership, shocks |
| Network / multiplex models | Coalitions, blocs, bridges, affinity structure | Captures relational context missed by country-level models | Community assignments depend on graph construction | Coalition pressure, bloc membership, diffusion. [36][13] |
| RAG/LLM synthesis | Evidence-grounded narrative explanation | Excellent for document retrieval and readable synthesis | Hallucination and attribution risk; not causal by itself | Final evidence-summary layer only. [17] |

The key conclusion from Theme A is that **state-of-the-art motivation inference should be multi-view**: votes estimate revealed diplomatic behavior; speeches and vote explanations estimate publicly stated reasoning; geopolitical covariates model incentives and constraints; networks capture coalition structure; and causal designs test specific mechanisms. No single source identifies “true motive.”

## State of the art for extracting context from heterogeneous UN documents

### Document representation and preprocessing

The UN corpus is heterogeneous across decades, document types, languages and formatting. Official voting records, PV meeting records, draft resolutions, adopted resolutions, committee reports and modern machine-readable XML should therefore be normalized into a shared document graph keyed by UN document symbols, dates, organ, agenda item, resolution/draft number and state identity. The UN Digital Library’s voting records already link related drafts, resolutions and meeting records, and DGACM publishes machine-readable Akoma Ntoso XML for increasingly recent resolutions with metadata including sponsors, voting information, subject classifications and SDG references. [37][38]

A robust preprocessing stack should include document-symbol normalization; PDF/XML/text extraction; page and paragraph preservation; speaker segmentation; language detection; sentence segmentation; resolution-reference linking; member-state entity normalization; temporal normalization; deduplication of translated/duplicated passages; and provenance storage down to page/paragraph offsets. Because official PV records are edited and translated rather than raw speech transcripts, the system should preserve the distinction between original-language delivery, translated official text and machine-translated versions used for model training. [5]

Entity linking is unusually important. Country names change historically; governments succeed earlier states; speakers can represent groups rather than only their own countries; resolutions can have drafts, revised drafts and amendments; and a single meeting can contain multiple votes. UNGA-DM’s `decision_id` approach is an excellent model for event identity because it distinguishes final passage from amendments, motions and separate votes while linking them to source documents. [6]

### Topic and discourse extraction

Classical topic modeling remains useful for exploratory corpus analysis. LDA models documents as mixtures over latent topics. [39] Structural Topic Models extend this idea by allowing document-level covariates to affect topic prevalence or content, which makes STM particularly well suited to testing whether rhetoric changes by state, period, region, government type or vote choice. [40][33]

For UN records, topic models should not be used as the final motivation classifier. Their highest value is upstream: discover recurring issue clusters, generate strata for annotation, detect historical topic drift and provide interpretable covariates. Issue-specific models are likely to outperform one global motive model because “abstention” on a budget resolution, an occupation-related resolution and a sanctions resolution can mean very different things.

### Transformer models, multilinguality and long context

BERT established the now-standard paradigm of pre-trained contextual encoders fine-tuned for downstream tasks. [41] For UN texts, multilingual transformers such as XLM-R are especially attractive because XLM-R was trained across 100 languages and supports cross-lingual transfer, allowing a model trained largely on English annotations to be tested on other official-language texts. [19]

Meeting records can exceed conventional model context limits. The practical choices are therefore hierarchical encoding, chunk selection, sparse-attention long-document models or retrieval-first architectures. Hierarchical Transformers have been developed specifically for multi-document summarization, and long-document research consistently finds that document length requires special selection or sparse-attention strategies rather than naive truncation. [42][43][44]

For motivation inference, **retrieval before generation** is preferable to sending an entire meeting record to an unconstrained generative model. Retrieve the resolution text, relevant speaker’s intervention, nearest explicit explanation-of-vote passages, earlier interventions by that state, and a small set of historical analogues. RAG was designed to combine a generative model with an external retrievable knowledge store; in this application the external store can also provide provenance and auditability. [17]

### Stance, arguments and sentiment

Stance detection should be the semantic core. Stance asks whether a speaker supports, opposes or is neutral toward a specific target, and benchmark work explicitly distinguishes stance from sentiment. A state can use negative emotional language about a conflict while supporting the resolution, or praise the resolution’s goal while abstaining because of one clause. [34][35]

Argument mining is more directly connected to motivation. End-to-end argument mining separates argumentative components such as claims and premises and predicts support or attack relationships. Adapted to UN records, the task becomes: identify the **position claim**, the **reason**, the **targeted provision/actor**, and the relation between them. Examples of domain-specific rationale labels could include legal compatibility, sovereignty/non-interference, humanitarian necessity, procedural objection, inadequate wording, implementation feasibility, financial burden, sanctions proportionality, alliance solidarity and negotiation-process concerns. The argument-mining literature shows that structured claims-and-premises extraction is technically feasible, although domain-specific annotation is required. [18]

Sentiment and emotion analysis should be treated as secondary features, not substitutes for stance or argument. Diplomatic language is conventionally restrained, and sentiment can be directed toward an actor or situation rather than the proposition being voted on. The UN General Debate literature nevertheless shows that rhetorical tone and sentiment are legitimate dimensions of diplomatic text analysis when interpreted cautiously. [27]

### Method comparison for document understanding

| Task | Low-complexity baseline | Stronger model | Recommended role | Evaluation |
|---|---|---|---|---|
| Issue classification | TF-IDF + logistic regression | Transformer classifier | Route records to issue-specific models | Macro-F1, per-class F1 |
| Speaker segmentation | Rules/regex + country lexicon | Sequence tagger | Essential preprocessing | Segment precision/recall |
| Stance toward resolution | Lexical/rule baseline | Fine-tuned multilingual transformer | Primary semantic feature | Macro-F1; calibration |
| Rationale classification | Bag-of-words classifier | Hierarchical transformer / LLM classifier | Map explanations to motivation taxonomy | Macro-F1; AUROC; hierarchical F1 |
| Argument components | BIO sequence tagging | Transformer span model | Extract claims/premises | Span F1 |
| Argument relations | Pairwise classifier | Joint argument parser | Link reason → position | Relation F1. Argument parsing has been modeled jointly in prior work. [18] |
| Topic discovery | LDA | STM / embedding clustering | Corpus exploration and strata | Topic coherence + human validity |
| Long-document retrieval | BM25 | Dense/hybrid retrieval | Select evidence for each state-vote | Recall@k, MRR, nDCG |
| Multilingual transfer | Translate-to-English | XLM-R / multilingual encoder | Cross-language robustness | F1 by language, transfer gap. [19] |
| Evidence synthesis | Extractive templates | RAG-guided LLM | Human-readable analytical output | Citation precision, factual consistency, expert rating. [17] |

## Data architecture, feature engineering and recommended pipelines

### Core datasets

| Dataset/source | Coverage and contents | Primary value | Important caveat |
|---|---|---|---|
| UN Digital Library voting data | GA and SC adopted-resolution voting records from 1946 onward | Official vote labels, document linkage | GA data omit failed drafts and paragraph/amendment votes in the standard dataset. [4][21] |
| UN official meeting records | Speeches, voting results, sponsors and explanations of vote | Closest official source for stated rationale | Statements are official edited records, not necessarily raw verbatim audio transcription in a linguistic sense. [1][5] |
| UNGA-DM | Full resolution-related UNGA decision sequences, including amendments, motions, separate and failed votes | Best research-grade UNGA behavioral backbone | Academic dataset, though constructed from official records; requires version pinning. [6][7] |
| UN General Debate Corpus | Historical country speeches, now spanning the post-1945 era | Independent measure of expressed preferences and issue salience | General Debate speech is not tied directly to a particular resolution. [27][2] |
| UN Peace & Security Data Hub | UNSC voting, membership, presidency, veto and topic data | Strong structured UNSC source; frequent updates | Adopted-resolution and broader draft-vote datasets have different coverage. [8] |
| DGACM Akoma Ntoso XML | Machine-readable resolutions with enriched metadata, recent-period coverage | Structured text, sponsors, subjects, vote metadata | Coverage starts much later than 1946 and varies by body. [37][38] |
| Bailey–Strezhnev–Voeten ideal points | Derived dynamic foreign-policy preference measures | Compact historical alignment features | Low-dimensional measure can hide issue-specific structure. [10][26] |

### Feature engineering

A serious motivation model should combine five feature families.

**Textual features** should include resolution embeddings, speaker-statement embeddings, stance scores, extracted rationale categories, claim/premise structure, legal-term frequencies, named actors, references to Charter provisions, sanctions, sovereignty, humanitarian law and implementation concerns. Topic shares from STM or another issue model can serve both as predictors and as stratification variables. STM is expressly designed to incorporate document covariates when modeling topic prevalence/content. [33]

**Temporal features** should include prior votes on the same agenda item, change in government, recent state-level ideal-point movement, lagged bilateral alignment, time since prior related resolution, Security Council tenure month, and pre-/post-crisis windows. Dynamic ideal-point research demonstrates that state preferences are not static, while the UNSC political-economy literature shows that timing around Council tenure can contain substantive information. [10][14]

**Geopolitical features** should include alliance ties, regional organization and voting-bloc membership, similarity to major powers, co-sponsorship, colonial/historical relationships, conflict involvement and network-community membership. Research on UN voting networks and multiplex communities demonstrates that voting and speech similarities can expose meaningful affinity structures. [36][13]

**Economic features** should include GDP, trade dependence, bilateral aid, IMF/World Bank exposure, sanctions exposure, energy or commodity dependence where relevant, and aid concentration. Prior UN voting research shows why such covariates matter for hypotheses about material incentives, although their presence should not by itself be interpreted causally. [16][15][32]

**Institutional features** should encode GA versus SC, permanent versus elected SC member, sponsor/co-sponsor status, amendment versus final passage, vote threshold, whether a draft ultimately passed, whether the vote was designated important by a government such as the United States, and whether the state spoke before or after voting. UNGA-DM explicitly captures multiple decision types, and the institutional rules differ materially between the General Assembly and Security Council. [6][24][23]

### Recommended modular pipeline

```mermaid
flowchart LR
    A[Official UN vote and document sources] --> B[Document ingestion and versioning]
    B --> C[Normalize symbols, dates, states, speakers]
    C --> D[Decision graph: resolution, draft, amendment, meeting, vote]
    C --> E[Text segmentation and multilingual alignment]

    D --> F[Vote-history and institutional features]
    E --> G[Issue / topic model]
    E --> H[Stance detection]
    E --> I[Argument and rationale extraction]
    E --> J[Entity and provision linking]

    F --> K[Geopolitical / economic covariates]
    G --> L[Evidence fusion]
    H --> L
    I --> L
    J --> L
    K --> L

    L --> M[Vote model: Yes / Abstain / No]
    L --> N[Stated-rationale model]
    L --> O[Latent preference / incentive model]

    M --> P[Calibrated motivation inference]
    N --> P
    O --> P

    P --> Q[Retrieval-grounded explanation]
    Q --> R[Human review, audit trail, uncertainty]
```

This pipeline deliberately produces three intermediate outputs instead of one: a vote model, a stated-rationale model and a latent preference/incentive model. That separation prevents a common interpretive error in which the model simply learns that countries aligned with a bloc usually vote together and then labels bloc membership as the “reason.”

### Implementation notes

The **ingestion layer** should prefer official downloadable datasets, machine-readable XML and APIs rather than web scraping. The UN Digital Library exposes XML, JSON and Python search interfaces, while its terms explicitly state that scraping or automated downloading requires approval. [45][22] Data snapshots should be stored immutably with source date, retrieval date, checksum and source identifier because official datasets are periodically updated. The Peace & Security Data Hub, for example, updates several Security Council datasets monthly, daily or on an ad hoc schedule. [8]

The **document graph** should use a relational database or graph database with canonical entities for `state`, `speaker`, `meeting`, `agenda_item`, `draft`, `resolution`, `decision`, `vote`, `statement`, `paragraph`, `sponsor` and `source_document`. The UNGA-DM `decision_id` convention provides an instructive pattern for uniquely representing different procedural votes. [6]

The **retrieval layer** should be hybrid: BM25 lexical retrieval plus dense embeddings, with hard metadata filters on state, meeting, resolution and date. The retrieved evidence bundle should always preserve page/paragraph provenance. RAG should then synthesize from that bundle rather than from unrestricted model memory. [17]

The **model layer** should start with transparent baselines—multinomial logistic regression, gradient boosting and TF-IDF—before transformer models. This is essential for understanding the incremental value of sophisticated NLP. Political text methodology emphasizes that automated outputs need domain-specific validation rather than assuming complexity implies validity. [3]

For long documents, prefer **retrieve-then-encode** or hierarchical encoders before attempting extremely large-context end-to-end generation. Hierarchical Transformer work demonstrates the utility of modeling documents above the sentence level, while long-document studies document the computational and representational challenges of standard self-attention. [42][43]

For multilinguality, maintain a **parallel evaluation track**: original-language official record → multilingual encoder versus official English translation → English encoder. XLM-R provides a well-established baseline for cross-lingual representation and transfer. [19]

## Evaluation, annotation and prioritized experiments

### Evaluation should be multi-level

Vote prediction is easiest to quantify but is insufficient. Use **macro-F1**, class-specific precision/recall/F1 and balanced accuracy for yes/abstain/no because class distributions can be highly unequal. Report confusion matrices, particularly abstain-versus-no and abstain-versus-yes errors. For probabilistic outputs, use log loss, Brier score and calibration curves.

For stance and rationale extraction, evaluate at both **sentence/span level** and **state-decision level**. Span extraction should use exact/overlap F1; stance and rationale categories should use macro-F1. Argument relation extraction should report relation F1 separately from component identification because the latter can be high even when the logical structure is wrong. End-to-end argument-mining work similarly separates component identification from relation structure. [18]

For retrieval, use Recall@k, MRR and nDCG with human-annotated relevant passages. A motivation report that identifies the correct vote but retrieves an irrelevant speech should count as a failure.

For text-derived latent positions, use **construct validation**: correlation with known ideal points, expert-coded cases, policy-specific votes and within-country historical shifts. Wordscores’ original formulation explicitly emphasizes uncertainty in estimated positions, and political text methodology emphasizes external validation rather than relying on model fit alone. [11][3]

For causal components, report treatment-effect estimates with confidence or credible intervals, pre-trend tests where applicable, sensitivity to controls/specification and placebo tests. Different identification strategies should be treated as answering mechanism-specific questions rather than folded into one “motivation score.” Studies of aid, sanctions and UN voting use structural models, instrumental-variable approaches and synthetic control precisely because ordinary correlations cannot separate these pathways. [16][32][29]

### Validation strategy

Random train/test splits would overstate generalization because adjacent years, repeated resolutions and the same states leak highly correlated information across partitions. The preferred validation suite is:

1. **Out-of-time:** train on earlier years and test on later periods.
2. **Leave-country-out:** test on states unseen during training.
3. **Leave-issue-out:** evaluate whether rationale extraction transfers across issue domains.
4. **Leave-crisis-out:** hold out an entire conflict or diplomatic episode.
5. **Cross-language:** train primarily on English and test on aligned French/Spanish/etc.
6. **Cross-organ:** test whether UNGA-trained models transfer to UNSC and vice versa.
7. **Counterfactual ablations:** remove text, remove vote history, remove geopolitical features and remove economic features to measure each information source’s marginal contribution.

### Automated annotation and active learning

A practical taxonomy should be hierarchical. At level one: **substantive support**, **substantive opposition**, **procedural/legal reservation**, **strategic/coalitional**, **material/economic**, **domestic-political**, **humanitarian/normative**, and **unclear/mixed**. Level two can distinguish, for example, sovereignty, territorial integrity, proportionality, Charter competence, sanctions design, wording, implementation, alliance solidarity or negotiation-process concerns.

Seed labels should come from **explicit explanations of vote** in meeting records. A rules-plus-LLM bootstrap can retrieve passages containing formulas such as “we voted in favour because…,” “we abstained because…,” or diplomatic variants; humans should then verify those passages and annotate the reason. Official meeting records explicitly contain explanations of votes, making this a much better annotation starting point than generic political speeches. [1]

Active learning is well suited because labels are expensive but raw UN text is abundant. Classical active learning selects informative unlabeled examples for human annotation and can reduce the number of labeled instances needed to reach a target accuracy. [20] In practice, use a mixture of uncertainty sampling, diversity sampling and deliberate oversampling of abstentions, rare rationale categories, low-resource languages and ambiguous multi-reason cases.

### Prioritized experimental program

| Priority | Experiment | Research payoff | Success criterion |
|---|---|---|---|
| **P0** | Build 5–10k manually validated explanation-of-vote examples across GA and SC | Establishes whether “motivation” is operationally extractable | High inter-annotator agreement and ≥0.75 macro-F1 on broad rationale classes |
| **P0** | Baseline yes/abstain/no models: vote history only vs text only vs fused | Measures real incremental value of meeting text | Fused model improves out-of-time macro-F1 and calibration |
| **P0** | Amendment-level vs final-vote-only UNGA model | Tests whether richer UNGA-DM decision data reveal hidden preference | Significant gain on contentious resolutions or abstention interpretation. UNGA-DM makes this comparison possible. [6] |
| **P1** | Explicit-rationale retrieval benchmark | Determines whether evidence can be found reliably before generation | Recall@10 > 0.9 for annotated explanation passages |
| **P1** | Stance + argument multi-task transformer | Tests whether structured reasoning improves rationale classification | Better rationale F1 than stance-only classifier |
| **P1** | Multilingual cross-validation | Detects translation or language bias | Small and documented performance gap across major UN languages |
| **P1** | Historical regime robustness | Tests temporal drift | Stable ranking/calibration after period-specific retraining |
| **P2** | Network-augmented model | Quantifies coalition/bloc influence | Out-of-time gain over country-level covariates; interpretable community effects |
| **P2** | Aid/sanctions mechanism study | Moves from prediction toward causal influence | Pre-registered identification, placebo robustness, defensible assumptions |
| **P2** | RAG-generated analyst briefs | Tests end-user usefulness | High citation precision, expert factuality and low unsupported-attribution rate |
| **P3** | Joint latent-variable model of text, vote and incentives | Highest theoretical payoff | Recovers interpretable latent dimensions and improves held-out likelihood without sacrificing calibration |

## Scalability, reproducibility, ethics and limitations

### Scalability and reproducibility

The corpus is large but tractable with modern data engineering because the expensive operations can be separated. Parse and normalize each source document once; store speaker-level chunks and embeddings; perform issue classification offline; and retrieve only small evidence sets for expensive transformer or LLM processing. The architecture should therefore be **batch-oriented for ingestion and feature extraction, indexed for retrieval, and event-driven for new votes**.

A reproducible stack could use Python with Polars/Pandas for ETL, DuckDB/PostgreSQL for structured data, an object store for source documents, Elasticsearch/OpenSearch for lexical retrieval, FAISS or a vector database for dense retrieval, Hugging Face Transformers for NLP, PyTorch for fine-tuning, MLflow or Weights & Biases for experiment tracking, DVC/lakeFS for dataset versioning, and Docker/Conda/uv lockfiles for environments. The academic side should also pin versions of UNGA-DM and ideal-point data because those resources are periodically revised. UNGA-DM exposes SQL, CSV, a codebook and an API, supporting reproducible scripted extraction. [6][7]

All released results should include a **model card**, data snapshot identifiers, annotation guidelines, label frequencies, train/test split rules, random seeds, hyperparameters, error analysis and a provenance record mapping every generated rationale to its source passages. The broader political-text literature treats such validation and transparency as essential rather than optional. [3]

### Legal and data-use constraints

The UN Digital Library states that Library-created content, data and metadata may be used free of charge for non-commercial purposes with appropriate acknowledgement, but automated scraping/downloading is not permitted without Library approval; re-use questions can require permissions. A production implementation should therefore prefer officially downloadable datasets and APIs, document its use case, and obtain permission before bulk harvesting outside supported interfaces. [22][45]

The UN Peace & Security Data Hub similarly marks datasets with specified reuse conditions; the Security Council voting dataset shown by the Hub is described as UN-copyrighted and available for non-commercial use with attribution. [8]

### Bias, attribution and multilinguality

The central ethical risk is **false attribution of intent**. A system should never write “State X voted no because it wanted Y” unless the evidence is an explicit statement or a strong causal design. Output language should distinguish:

**Stated:** “The representative said the delegation abstained because …”  
**Inferred:** “The textual and behavioral evidence is most consistent with …”  
**Predictive:** “Given prior voting and covariates, the model assigns … probability …”  
**Causal:** “Under the specified identification assumptions, the estimated effect of … is …”

This distinction is especially important because UN speeches are strategic public communications. The UN General Debate literature explicitly cautions that speeches can involve posturing and strategic signalling even while containing meaningful information about state preferences. [2]

Multilinguality introduces additional bias. Official records exist in six languages, but translation and editorial standardization can alter lexical signals. A system trained only on English risks learning features of official translation rather than the underlying diplomatic expression. The recommended mitigation is parallel evaluation on original-language and official translated text, multilingual encoders, language-specific calibration and reporting of performance by language. XLM-R provides a well-established cross-lingual baseline, but cross-language transfer is not guaranteed to be uniform. [5][19]

Historical bias also matters. The vocabulary of sovereignty, colonialism, development, terrorism, human rights and international law changes over time, as do UN membership and voting blocs. Dynamic preference models were developed in part because static measures can misinterpret such change. [10]

### Fundamental limitations

The most important limitation is epistemic: **votes and speeches are observable diplomatic behavior, not direct observations of internal decision-making**. Cabinet discussions, bilateral pressure, private negotiations and intelligence may be absent from the UN record. Meeting records can therefore support inference about publicly articulated reasons and revealed diplomatic preferences much more strongly than they can establish hidden intent.

Second, recorded votes are selected. The majority of General Assembly resolutions are adopted without a vote, and the official UN voting dataset does not include votes on failed drafts or individual paragraphs; this creates non-random missingness if one studies only standard UN roll-call data. UNGA-DM substantially improves this by adding consensus and non-final decisions, but researchers must still model the selection process that determines whether a recorded vote occurs. [1][6]

Third, abstention is heterogeneous. It can indicate compromise, insufficient support, legal reservation, coalition balancing, strategic ambiguity, opposition to specific language, or a desire not to block adoption. Treating it as a numeric midpoint between yes and no imposes a substantive assumption that should be tested rather than assumed.

Fourth, correlation between external incentives and voting does not uniquely identify influence. Research on aid and UNSC/UNGA behavior produces evidence consistent with strategic inducement, but these literatures also demonstrate why preference, susceptibility and incentive mechanisms must be modeled separately. [16][14]

Fifth, model performance can be misleadingly high if the system memorizes countries, recurring resolutions or historical blocs. Temporal and country-level holdouts are therefore essential.

### Suggested visualizations

The most informative visual package would contain five complementary views:

1. **State–issue timelines** showing a country’s yes/abstain/no sequence, text-derived stance, ideal point and major geopolitical covariates over time.
2. **Resolution decision trees** visualizing draft → amendment → paragraph votes → final passage, especially using UNGA-DM’s resolution-process structure. [6]
3. **Multiplex coalition networks** with one layer for vote similarity and one for speech/text similarity, following prior work that combines UN votes and speeches. [13]
4. **Model-performance charts** comparing vote-only, text-only, covariate-only and fused models under random, out-of-time and leave-country-out evaluation.
5. **Motivation-evidence dashboards** in which each inferred rationale is accompanied by the vote, confidence interval, top evidence passages, argument structure and competing alternative explanations.

The central analytical recommendation is therefore a **modular evidence-fusion system rather than a single end-to-end “motive detector.”** The strongest scientific design will treat motivation as a hierarchy of increasingly ambitious claims: first recover the vote accurately; then extract what the delegation explicitly said; then infer issue-specific preferences; then model strategic constraints and incentives; and only in carefully identified settings estimate causal influence. That structure aligns the system’s language with what UN documentary evidence and current social-science methods can actually support. [3][2][6]

## Sources

*Reconstructed Nov 2026. The original citation markers (`cite…turn…`) were broken and carried no reference list. Each marker was mapped to a source from what the surrounding text says it supports (markers sharing an ID share a source). † = best guess from context; ? = not identified. Check before citing.*

[1] UN Dag Hammarskjöld Library — General Assembly Documentation: Meeting Records (research guide). https://research.un.org/en/docs/ga/meetings †

[2] Jankin, Baturo & Dasandi — Words to Unite Nations: The Complete United Nations General Debate Corpus, 1946–present (Journal of Peace Research 62(4), 2025). https://doi.org/10.1177/00223433241275335

[3] Grimmer & Stewart — Text as Data: The Promise and Pitfalls of Automatic Content Analysis Methods for Political Texts (Political Analysis 21(3), 2013). https://doi.org/10.1093/pan/mps028

[4] UN Dag Hammarskjöld Library — UN Voting: UN Digital Library voting data (research guide). https://research.un.org/en/docs/unvoting/undl †

[5] UN Department for General Assembly and Conference Management — Verbatim Reporting Service (page not recovered). †

[6] Fjelstul, Hug & Kilby — Decision-Making in the United Nations General Assembly: A Comprehensive Database of Resolutions, Decisions, and Votes (UNGA-DM; Villanova School of Business WP #56, 2022). https://ideas.repec.org/p/vil/papers/56.html

[7] UNGA-DM database — codebook, CSV, SQL and API. https://unga-dm.unige.ch/

[8] UN Peace and Security Data Hub — Security Council data. https://psdata.un.org/

[9] UN Peace and Security Data Hub — Security Council Data: Vetoes Since 1946. https://psdata.un.org/dataset/DPPA-SCVETOES

[10] Bailey, Strezhnev & Voeten — Estimating Dynamic State Preferences from United Nations Voting Data (Journal of Conflict Resolution 61(2), 2017). https://doi.org/10.1177/0022002715595700

[11] Laver, Benoit & Garry — Extracting Policy Positions from Political Texts Using Words as Data (American Political Science Review 97(2), 2003). https://doi.org/10.1017/S0003055403000698

[12] Baturo, Dasandi & Mikhaylov — Understanding State Preferences with Text as Data: Introducing the UN General Debate Corpus (Research & Politics 4(2), 2017). https://doi.org/10.1177/2053168017712821

[13] Pomeroy, Dasandi & Mikhaylov — Disunited Nations? A Multiplex Network Approach to Detecting Preference Affinity Blocs using Texts and Votes (arXiv 1802.00396, 2018; withdrawn, superseded by arXiv 1806.00615). https://arxiv.org/abs/1802.00396

[14] Kuziemko & Werker — How Much Is a Seat on the Security Council Worth? Foreign Aid and Bribery at the United Nations (Journal of Political Economy 114(5), 2006). https://doi.org/10.1086/507155

[15] Dreher, Sturm & Vreeland — Global Horse Trading: IMF Loans for Votes in the United Nations Security Council (European Economic Review 53(7), 2009). https://doi.org/10.1016/j.euroecorev.2009.03.002

[16] Carter & Stone — Democracy and Multilateralism: The Case of Vote Buying in the UN General Assembly (International Organization 69(1), 2015). https://doi.org/10.1017/S0020818314000186

[17] Lewis et al. — Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (NeurIPS 2020). https://arxiv.org/abs/2005.11401

[18] Eger, Daxenberger & Gurevych — Neural End-to-End Learning for Computational Argumentation Mining (ACL 2017). https://aclanthology.org/P17-1002 †

[19] Conneau et al. — Unsupervised Cross-lingual Representation Learning at Scale (XLM-R; ACL 2020). https://aclanthology.org/2020.acl-main.747

[20] Settles — Active Learning Literature Survey (University of Wisconsin–Madison, CS Technical Report 1648, 2009). https://minds.wisconsin.edu/handle/1793/60660

[21] UN Dag Hammarskjöld Library — United Nations General Assembly Voting Data (dataset). https://digitallibrary.un.org/record/4060887

[22] UN Digital Library — terms of use (non-commercial reuse with attribution; scraping/automated download needs Library approval) (page not recovered). †

[23] UN General Assembly — Rules of Procedure. https://www.un.org/en/ga/about/ropga/ †

[24] Charter of the United Nations, Art. 18 (GA voting) and Art. 27 (SC voting, veto). https://www.un.org/en/about-us/un-charter/full-text †

[25] UN Security Council — Provisional Rules of Procedure. https://main.un.org/securitycouncil/en/content/provisional-rules-procedure-0 †

[26] Voeten, Strezhnev & Bailey — United Nations General Assembly Voting Data (Harvard Dataverse). https://doi.org/10.7910/DVN/LEJUQZ

[27] UN General Debate Corpus (UNGDC) — data and documentation. https://www.ungdc.bham.ac.uk/ †

[28] A UN application of Wordscores with EU/US/Russian reference texts — not identified; likely Mitra 2024 or Jankin, Baturo & Dasandi 2025. ?

[29] Mitra — Words That Matter (Research & Politics, 2024). https://doi.org/10.1177/20531680241272626

[30] Dreher, Sturm & Vreeland — Development Aid and International Politics: Does Membership on the UN Security Council Influence World Bank Decisions? (Journal of Development Economics 88(1), 2009). †

[31] Dreher, Nunnenkamp & Thiele — Does US Aid Buy UN General Assembly Votes? A Disaggregated Analysis (Public Choice 136, 2008). †

[32] A study of aid/sanctions and UN voting using structural, instrumental-variable or synthetic-control designs — not identified. ?

[33] Roberts, Stewart, Tingley et al. — Structural Topic Models for Open-Ended Survey Responses (American Journal of Political Science 58(4), 2014). https://doi.org/10.1111/ajps.12103

[34] Mohammad, Kiritchenko, Sobhani, Zhu & Cherry — SemEval-2016 Task 6: Detecting Stance in Tweets (SemEval 2016). https://aclanthology.org/S16-1003

[35] Mohammad, Sobhani & Kiritchenko — Stance and Sentiment in Tweets (ACM Transactions on Internet Technology 17(3), 2017). †

[36] Pomeroy, Dasandi & Mikhaylov — Multiplex Communities and the Emergence of International Conflict (PLoS ONE 14(10): e0223040, 2019). https://doi.org/10.1371/journal.pone.0223040

[37] UN DGACM — machine-readable UN resolutions in Akoma Ntoso XML (page not recovered). †

[38] A second page on machine-readable UN resolution metadata (sponsors, votes, subjects, SDGs) — not identified. ?

[39] Blei, Ng & Jordan — Latent Dirichlet Allocation (Journal of Machine Learning Research 3, 2003). https://www.jmlr.org/papers/v3/blei03a.html

[40] Roberts, Stewart & Tingley — stm: An R Package for Structural Topic Models (Journal of Statistical Software 91(2), 2019). https://doi.org/10.18637/jss.v091.i02 †

[41] Devlin, Chang, Lee & Toutanova — BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (NAACL 2019). https://aclanthology.org/N19-1423

[42] Liu & Lapata — Hierarchical Transformers for Multi-Document Summarization (ACL 2019). https://aclanthology.org/P19-1500

[43] Beltagy, Peters & Cohan — Longformer: The Long-Document Transformer (arXiv 2004.05150, 2020). https://arxiv.org/abs/2004.05150 †

[44] A second long-document modelling study (sparse attention / content selection) — not identified; e.g. Zaheer et al., Big Bird (NeurIPS 2020). ?

[45] UN Digital Library — search interfaces and export formats (XML, JSON, Python) (page not recovered). †
