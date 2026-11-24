# Showing *why* states voted as they did — approach, integration, risks

> **Legacy (Nov 2026).** The earlier GA-first design. Superseded by `../vote_rationale_decisions.md`, which took over everything still relevant (SC first; whole-sentence binary classifier instead of LLM span highlighting; LLM only for pre-labelling). Kept for the GA details and the verification log (§2, §7, §11).

*Status: design proposal, Nov 2026. Scope: UNGA first (session 79 corpus), SC later.*
*Inputs: `research_report_vote_motivations.md`, `research_report_justification_extraction.md`, `../ga79_meeting_records_corpus.md`, repo `CLAUDE.md`.
The first draft marked claims about app internals and GA procedure as "(verify)". These have since
been checked against the code (`app/un_data_stream/data/{db,repository,reloader}.py`, `app/data.py`,
`app/features/resolution_list.py`, `app/pages/profile_page.py`), the local Postgres snapshot, and the
GA Rules of Procedure; results are marked **[verified]** and summarised in §11.*

## 0. TL;DR

1. **Change the object.** The tool cannot show *motivation*. It can show, reliably, **what a delegation
   said on the record about its vote**. Every UI string, table name and field should say "statement",
   "explanation of vote" or "stated reason" — never "why", "motive" or "because".
2. **Most of the hard work is not NLP; it's linkage, and linkage is mostly deterministic.** UN meeting
   records have a rigid procedural grammar (presiding officer announces "explanations of vote before /
   after the voting", italic narration of the vote, the `(resolution 79/183)` tag, `vote label/list`
   paragraphs). That grammar lets us find explanations of vote (EOVs) and tie them to a specific
   decision **without any model**. Retrieval pipelines (BM25 + dense + cross‑encoder) from
   `research_report_justification_extraction.md` are only needed for the long tail (general debate, earlier committee debate),
   which is lower value and lower reliability — defer it.
3. **Ship in tiers, each strictly more interpretive than the last, each gated on measured precision:**
   - **Tier A — deterministic, no LLM:** "Country X made a statement in explanation of vote on this
     resolution" + the full statement text (or the draft‑specific portion) + link to
     `docs.un.org/<symbol>`. Failure modes are only parsing and linkage errors, which are checkable.
   - **Tier B — rules:** detect the *stated position* sentence ("we voted against", "abstained",
     "dissociate from paragraph 8", "had intended to vote in favour") and compare it with the recorded
     vote. Gives reliable badges like *"voted Yes, stated reservations"*.
   - **Tier C — LLM as highlighter, not author:** an offline LLM picks the minimal **verbatim** span(s)
     that state a reason. Every span is machine‑checked to be an exact substring of the source; the full
     statement is always shown around it. The LLM can choose badly, but it cannot put words in a
     delegation's mouth.
   - **Tier D — deferred:** reason categories, aggregate "what does X typically object to", paraphrases.
     Only after a validated gold set shows they meet a precision bar.
   - **Never in the tool:** generated "why" narratives, chat/RAG Q&A, inferred hidden motives, aid/alliance
     covariate explanations.
4. **The biggest bottlenecks are coverage, not models:** (i) UNGA's "explain once" convention puts most
   EOVs for committee‑originated resolutions in the **committee** records, which are **summary records**
   (2nd–6th) or **missing** (First Committee PV.14–33 for session 79 — and 38 of the session's 113
   recorded votes are First Committee drafts **[verified]**); (ii) the vote data in the tool is
   final plenary votes only **[verified]**, while many statements concern **amendments, separate
   paragraph votes or the committee vote**; (iii) historical sessions need a different parser (scans/OCR); (iv) speaker‑boundary
   errors (~2–3%, ~12% in Fifth Committee) could attribute one country's words to another — the single
   worst failure for this feature.
5. **Expect a spotlight, not a map.** On a contested resolution maybe 5–20 delegations explain; most of
   the 193 never do on most votes. The UI must distinguish *"no statement found"* from *"records not
   available"* and must not imply that silence means anything.
6. **Seriously consider the Security Council early.** SC records are verbatim, every vote is followed by
   statements from members in the same meeting, there are only 15 voters, and explanation rates are
   high. It is structurally easier and higher‑coverage than the GA. Caveat **[verified]**: the
   database currently holds GA data only (`resolution_outcomes.source_dataset = 'GA'` for all 20,833
   rows), so SC needs its votes ingested by `undl-ingest` first.

---

## 1. What can honestly be claimed — the claim ladder

`research_report_vote_motivations.md` correctly separates *observed vote / stated rationale / inferred preference / causal motive*.
For a public tool that must not hallucinate, map this to what is displayable:

| Level | Example wording | Evidence needed | In the tool? |
|---|---|---|---|
| L0 Vote | "Voted No" | voting record | already there |
| L1 Statement exists | "Made a statement in explanation of vote after the voting (A/79/PV.47)" | structural linkage | **Tier A** |
| L2 Stated position | "Said it voted against / abstained / dissociates from OP 8" | rule match on a sentence in that statement | **Tier B** |
| L3 Stated reason (verbatim) | highlighted quote: *"…prejudges the outcome of negotiations…"* | verbatim span, substring‑verified | **Tier C** |
| L4 Reason category | chip: *procedural / legal / drafting / process* | validated classifier | Tier D (maybe) |
| L5 Paraphrased reason | "Objected that the text prejudges negotiations" | abstractive, needs entailment + review | only human‑reviewed, maybe never |
| L6 Inferred preference | ideal point, bloc alignment | statistical model | already partly there (alignment); keep separate |
| L7 Motive / cause | "voted No because of US aid" | identified causal design | **no** |

Rule of thumb for the product: **anything above L3 must be visibly separable from the source text and
removable without breaking the feature.** The feature must still be useful if every model output is
discarded (this is the "three data layers" idea from `research_report_justification_extraction.md`, applied to UI).

Also: public statements are diplomatic acts (signalling, bloc messaging, post‑hoc framing). That's fine —
"what they said on the record" is a legitimate, interesting object — but the UI copy should say it once,
plainly, in an info tooltip.

## 2. What the data actually gives us

### 2.1 Where explanations live in the UNGA process

- A typical contested resolution: draft `A/C.3/79/L.xx` negotiated and **voted in a Main Committee**
  (possibly with amendments and separate paragraph votes first), then adopted in plenary from the
  committee report, often in a long batch meeting.
- Explanations come in several statement types, each structurally signposted by the presiding officer:
  - *introduction* of the draft by the main sponsor (sponsors are not supposed to explain their vote on
    their own proposal — their reasons sit in the introduction / general statement);
  - *general statements* / *explanations of position* (also on consensus adoptions);
  - *explanations of vote before the voting* (often announce the intended vote);
  - *explanations of vote after the voting*;
  - *statements after adoption* incl. **dissociations** from paragraphs of consensus texts;
  - *rights of reply* (heated, rarely about the vote — exclude or flag);
  - *vote corrections*: "Subsequently, the delegation of X informed the Secretariat that it had intended
    to vote …" (italic narration) or the same said in an EOV.
- **"Explain once" convention [verified]:** GA Rules of Procedure, Annex V (recommendations from
  decision 34/401): a delegation should, as far as possible, explain its vote only once on the same
  proposal, *either* in the Main Committee *or* in plenary, unless its plenary vote differs from its
  committee vote. Consequence: **for committee‑origin resolutions, the plenary record is sparse; the
  substance is in the committee record.** Corollary for Tier B: a plenary EOV on a committee draft is
  itself a weak signal that the vote *changed* between committee and plenary.

### 2.2 What the session‑79 bundle covers

| Body | Record type | Status | Implication |
|---|---|---|---|
| Plenary | verbatim (PV) | complete except PV.76 | plenary‑origin drafts (`A/79/L.xx`) well covered; committee‑origin mostly only re‑explanations |
| First Committee | verbatim | **13 of ≥34 meetings; voting meetings PV.14–33 missing** | the committee with the *most* recorded votes (38 of 113) has essentially **no** EOVs available yet |
| 2nd–6th Committees | **summary** (SR) | present | EOVs available but Secretariat third‑person paraphrase; must be labelled, never shown as a quote |
| Fifth Committee | summary | parse precision 88% | low priority (few recorded votes) but handle carefully |

Useful structural fields already present: `role` (presiding/speaker), `style == italic` procedural
narration, `kind == vote label / vote list`, `affiliation`, `affiliation_extra` ("on behalf of …"),
`spoke_in`, `form`, `first_para/last_para`, resolution `drafts`, `committee_reports`, `adoption_note`
(gives yes‑no‑abstain and meeting number for all 343), and the `(resolution 79/183)` tag that the
existing notebook already finds for all 343 resolutions.

### 2.3 Numbers to measure before committing

**Already measured [verified]** (local Postgres snapshot, `resolution_outcomes`, `session_label = '79'`,
origin taken from the `draft` symbol prefix; 336 rows because the DB has no duplicate "A‑B" rows):

| Origin of draft | Recorded vote | Without a vote | Record type available for EOVs |
|---|---|---|---|
| Plenary (`A/79/L.xx`) | **45** | 66 | verbatim PV — best case |
| First Committee | **38** | 32 | committee voting meetings missing; plenary PV only |
| Second Committee | 8 | 31 | summary records |
| Third Committee | 15 | 33 | summary records |
| Fourth Committee | 4 | 8 | summary records |
| Fifth Committee | 3 | 37 | summary records (88% parse precision) |
| Sixth Committee | 0 | 16 | — |
| **Total** | **113** | **223** | |

So the **plenary‑origin drafts are both the largest group (40% of recorded votes) and the best‑quality
records** — a strong argument for doing the plenary linker first. Only 30 recorded votes depend on
summary records, and 38 are blocked by the First Committee gap. (Many Palestine‑related texts are
plenary‑origin, not Fourth Committee, which is why C.4 is small.)

**Still to measure:**
- For the recorded votes, how many (country, resolution) pairs have ≥1 linked statement — plenary vs committee? how many (country, resolution) pairs have ≥1 linked statement — plenary vs committee?
- Share of No/Abstain votes that have a statement (likely much higher than for Yes).
- Share of statements that concern a *cluster* of drafts, an amendment, or a separate vote rather than
  the final text.
- How many statements are group statements ("on behalf of …").

These numbers decide whether the feature is a headline or a footnote, and which body to do first.

## 3. Approaches considered

| Approach | Reliability | Coverage | Effort | Fits the tool (read‑only Dash on Postgres) | Verdict |
|---|---|---|---|---|---|
| **Structural EOV linkage** (procedural grammar + symbols + speaker turns) | very high, checkable | the core high‑value cases | low–medium | yes: offline table, tiny | **Do first (Tier A)** |
| **Rule‑based position extraction** | high precision, misses paraphrases | most EOVs state position formulaically | low | yes | **Tier B** |
| **LLM verbatim span highlighting**, substring‑verified, vote‑blind | quotes cannot be fabricated; selection can be wrong | same as A | medium | yes: offline batch, stored results | **Tier C** |
| LLM reason categories (taxonomy from `research_report_justification_extraction.md`) | ~75% class agreement in comparable work (Peez & Scherzinger) [1]; humans themselves κ≈0.64 | same | medium–high incl. gold set | yes, but needs validation | Tier D, gated |
| Hybrid retrieval (BM25 + dense + rerank) for non‑EOV debate | medium; linkage errors become misattribution | larger, incl. general debate | high | possible as "related debate" | defer; label as context, not explanation |
| LLM abstractive "why" summaries | low without review | any | low to build, high to verify | technically yes | **no** (or human‑reviewed only) |
| Live RAG / chat "why did X vote Y" | lowest; per‑request, unreproducible | any | medium | needs LLM at request time, keys, cost, latency | **no** |
| Latent preference / covariate / causal models | statistical, not statements | all states | high | partly exists (alignment) | separate research track; never as "reason" |

## 4. Recommended approach

### 4.1 Tier A — deterministic statement linkage (no model)

**Unit:** a *statement link* = (country, decision anchor, statement segment). Keep it at the decision
level, not "resolution", because the tool's final vote is only one of several decisions per resolution.

**Plenary algorithm (sketch):**
1. For each resolution, locate its adoption anchor in its adopting PV (`(resolution 79/xxx)` tag; meeting
   from `adoption_note`, not `meetings`, which is wrong for 7).
2. Segment the meeting into **procedural blocks** using presiding‑officer turns and italic narration:
   "explanation of vote before the voting on draft resolution(s) …", "the Assembly will now take a
   decision on …", vote list, "was adopted … (resolution …)", "explanation of vote after the voting",
   "right of reply". Each block carries the set of draft symbols / numbers / titles it covers.
3. Every `role == speaker` turn inside an EOV block → candidate statement for every draft of that block.
4. If a block covers several drafts, split the speech into draft‑specific portions using explicit
   references inside the speech (symbol, "draft resolution III", title keywords). If not resolvable →
   keep the whole speech attached to the block with `link_scope = "cluster"` and say so in the UI.
5. Map `affiliation` → the tool's country code with a curated, 100%‑reviewed lookup (UN short names,
   "Iran (Islamic Republic of)", "Türkiye", legacy codes). Observers (State of Palestine, Holy See, EU)
   have no vote — keep but flag.
6. `affiliation_extra` "on behalf of …" → `collective = true`, store the group name; **do not**
   propagate to group members automatically (see §7).
7. Capture vote‑correction narration and attach it to (country, decision).

**Committee algorithm:** resolution → `drafts` (e.g. `A/C.3/79/L.25`) → find the committee meeting(s)
whose action segment names that draft → same block logic on the SR. Summary records are third‑person,
so "statement" here means "Secretariat summary of the statement" — store `form` and surface it.
Expect messier block detection; measure it separately.

**Output per link:** country, resolution symbol, draft symbol, body, meeting symbol, speech `seq`,
paragraph range, `statement_type` (EOV before/after, explanation of position, general statement,
introduction, dissociation, vote correction), `link_scope` (single draft / cluster / amendment /
separate vote / unclear), `collective`, `form`, `spoke_in`, `link_method`, text hash, corpus version.

### 4.2 Tier B — stated position via rules

Regex/lexicon over the linked segment (verbatim first‑person and summary third‑person variants):
voted in favour / against / abstained, will vote, "dissociate(s) from", "reservations on paragraph",
"would have voted", "intended to vote", "joined consensus but". Output: position + matched sentence
(exact offsets) + target (whole draft / paragraph N / amendment).

Then compare with the recorded vote → `consistent / differs / not comparable`. Every `differs` case is
reviewed manually at first: they will mostly reveal **linkage bugs**, committee‑vs‑plenary differences,
or amendment/separate‑vote statements — exactly the things we need to find before going public.

Reliable derived views that need nothing more than A+B:
- "Voted Yes, stated reservations" / "Joined consensus, dissociated from OP x".
- Per resolution: number of delegations that explained (a contestation signal).
- Per country: explanation rate, share of its No/Abstain votes it explained.

### 4.3 Tier C — LLM as a highlighter

Offline batch only; results stored in the DB with model id + revision, prompt version, timestamp.

- Input: one linked segment + decision metadata (symbol, title). **Recorded vote hidden** (vote‑blind
  first pass, as in `research_report_justification_extraction.md`).
- Output (JSON): `reason_spans[]` as exact substrings (or char offsets), `target`, or
  `NO_EXPLICIT_REASON`. No chain‑of‑thought, no prose.
- **Mechanical guard:** reject any span that is not an exact substring of the segment (after
  whitespace normalisation). This turns "hallucinated quote" from a probabilistic risk into an
  impossible output.
- Remaining risks: wrong span chosen, span not actually a reason, span about a different draft in a
  multi‑draft speech. Mitigation: the UI shows the full segment with the span highlighted, so a bad
  highlight is visible and low‑harm; precision measured on a gold set; publish only when ≥ agreed bar.
- Prefer a pinnable model (open‑weight or a dated API snapshot). Never regenerate silently; a model
  change is a new versioned run.
- The "LLM" here is one option, not a requirement: a fine‑tuned small encoder doing sentence
  selection may match it locally. See §12.

### 4.4 Tier D — deferred, gated

Reason categories (Sundström et al. [2] top level + UNGA sublabels from `research_report_justification_extraction.md`), aggregates
("most common stated objection of country X"), one‑line paraphrases. Only if a gold set shows category
precision at the agreed bar; paraphrases only with human sign‑off per item. Aggregates over categories
compound errors — treat them as research outputs, not tool features, until validated.

### 4.5 Explicitly out of scope for the tool

Live LLM calls at request time; chat; RAG over the whole corpus; generated motive narratives;
"inferred reason" for states that said nothing; covariate‑based explanations (aid, alliances) presented
as reasons.

## 5. Reliability engineering

### 5.1 Failure‑mode catalogue

| Failure | Severity | Where | Guard |
|---|---|---|---|
| Words attributed to the wrong country (speech boundary error) | **critical** | parser | cross‑check EOV‑block speakers against `undl_speech_index`; require consistent speaker sequence; manual review of all EOV turns for first release session |
| Wrong country code mapping | critical | lookup | closed, reviewed table; unmapped → excluded, logged |
| Statement linked to the wrong draft in a cluster | high | Tier A step 4 | `link_scope="cluster"` when not explicit; show the cluster honestly |
| Statement about amendment / separate vote shown as explaining final vote | high | GA procedure | detect amendment / separate‑vote blocks; label target; Tier B target detection |
| Committee statement shown next to a plenary vote that differs | medium | explain‑once | label "statement at committee stage on draft X"; show both bodies |
| Summary record shown as a quote | high | SR | `form` drives styling ("Secretariat summary"), never quotation marks |
| Interpretation shown as original words | low–medium | `spoke_in` | "Official English interpretation of a statement in French" |
| Group statement read as individual position | medium | `affiliation_extra` | `collective` flag, shown as such |
| Silence read as "no reason" | medium | coverage gaps | three explicit states (statement / none found / records unavailable) |
| LLM picks a non‑reason span | medium | Tier C | full context shown; gold‑set precision bar; can be switched off |
| LLM fabricates quote | eliminated | Tier C | substring check |
| Stale output after corpus re‑parse | medium | pipeline | text hash per segment; invalidate model outputs on hash change |
| Vote correction ignored | low–medium | narration | capture and display |

### 5.2 Evaluation, sized for the tool (not a paper)

- **Tier A:** sample ~150 links stratified by body, block type, cluster vs single, verbatim vs summary;
  check speaker, country, decision, scope. Target: ≥99% correct country, ≥97% correct decision/scope
  (bar to be agreed). Also sample ~50 EOV blocks and check recall (did we miss speakers?).
- **Tier B:** precision of position extraction on the same sample; review 100% of `differs`.
- **Tier C:** ~200 segments double‑annotated (span‑level), report span precision and
  "is‑a‑reason" precision; adversarial set from `research_report_justification_extraction.md` (swapped country, neighbouring draft,
  generic statement). Ablation with/without vote shown.
- **Tier D:** the 500‑case programme in `research_report_justification_extraction.md` is the right size *if* categories are wanted.

## 6. Integration into Policy Pulse

### 6.1 Where the pipeline lives

Policy Pulse is a read‑only consumer of Postgres filled by `undl-ingest`. So:
- Parsing, linkage, rules and LLM runs belong **outside the app** — in `undl-ingest` or a sibling
  pipeline repo (janic's `notebooks/janic/session80_corpus.py` is the current parser; decide where it
  graduates to).
- New tables written by that pipeline, read by the app **[verified: how]**. There is no schema
  declaration in the app: `db.read_table(conn, name, columns)` (`app/un_data_stream/data/db.py:104`) is
  a thin `pd.read_sql_table`, and `DataRepository._load_from_postgres`
  (`app/un_data_stream/data/repository.py:204`) lists every table it reads explicitly (currently 8:
  `resolution_outcomes`, `resolution_votes`, `subject`, `resolution_subject`,
  `resolution_keyword_cloud`, `subject_closure`, `subject_broader`, `member_states`). Adding a table =
  one `read_table` call + an attribute + a key in `get_data()` + whatever `DataSnapshot` exposes. The
  schema itself is owned by `undl-ingest`.
- **Useful columns already exist but are not loaded [verified]:** `resolution_outcomes` stores
  `draft`, `meeting`, `committee_report`, `amended_draft`, `agenda`, `vote_note`, `related_documents`
  (see the comment at `repository.py:23`). `draft` and `meeting` are exactly the anchors Tier A needs, so
  linkage can key on the DB's own resolution rows instead of a second copy of resolution metadata.
  (`meeting` comes from the same catalogue as the bundle's `meetings`, so expect the same 7 wrong values
  — use the meeting number in the adoption note / PV tag as the source of truth.) Country codes in
  `resolution_votes` are ISO3 (202 distinct), and `member_states` holds multilingual names — a good seed
  for the affiliation → ISO3 mapping table.
- Sketch of new tables:
  - `meeting_statements` — one row per speech segment: meeting symbol, seq, para range, body, country
    code, affiliation raw, collective/group, form, spoke_in, text, text_hash.
  - `statement_links` — statement → resolution/draft: statement_type, link_scope, target, link_method,
    stated_position, position_sentence offsets, consistency with recorded vote.
  - `statement_highlights` (Tier C) — statement id, span offsets, model, prompt_version, run_id,
    review_status.
  - `statement_coverage` — per resolution & body: records available yes/no (drives "records unavailable").
- **Reload [verified]:** the reloader polls only `SELECT max(completed_at) FROM ingestion_runs WHERE
  status = 'success'` (`db.py:94`) and, when it moves, rebuilds the *whole* repository
  (`app/data.py:662` `reload_if_stale`). So new tables are picked up automatically **iff** the statement
  pipeline writes a successful `ingestion_runs` row when it finishes — a pipeline that writes statement
  tables without touching `ingestion_runs` would be invisible until the next vote ingestion or a restart.
  Agree this with `undl-ingest` (same table, or its own run type).

### 6.2 Memory and loading

**Verified constraints:** all data is read once into memory (`DataRepository`), the engine uses
`NullPool` and closes every connection after the load because the import happens in gunicorn's master
before fork (`db.py:53`), and **no callback queries Postgres today**. Each reload costs ~25 s CPU and a
full read of all tables per worker (`reloader.py:105`), and after the first reload copy‑on‑write
sharing ends, so every worker holds a private copy.

Implications:
- Putting statement **text** in the snapshot makes every reload and every worker heavier. Fine for
  session 79 (54k paragraphs, only EOV segments needed — a few MB); questionable across decades.
- Recommendation: load the **index** (`statement_links` without text: who made which kind of statement
  on which resolution, position, consistency) into the snapshot — it drives badges, counts and filters;
  fetch **text on demand** by id when a user expands a statement.
- That on‑demand fetch would be the app's **first request‑time DB access**. It needs its own engine
  created lazily per worker *after* fork (like the reloader's `read_marker`, `reloader.py:57`), a small
  pool, a timeout, and a graceful "statement text temporarily unavailable" fallback. Decide this
  consciously (§10); a simple alternative for the first release is "index + text both in memory,
  session 79 only".

### 6.3 UI

**What exists [verified]:** there is **no single‑resolution page** and **no per‑resolution vote map**.
`agreement_choropleth.py` maps *bilateral agreement* of a selected country over the filtered set, not
votes on one resolution. Resolutions appear as cards in the trends‑page resolution list
(`app/features/resolution_list.py`, cards built at ~line 451) — symbol (linked to a UNDL *search*),
date, session, consensus score, yes/no/abstain totals, and a vote indicator for the selected country and
any comparison countries (`create_vote_indicator`, line 32) — in the home page's recent‑resolutions
panel, and in the profile page's **"Notable Votes"** tables (`app/pages/profile_page.py:279`:
"Opposed resolutions — highest consensus first" / "Supported resolutions — lowest consensus first").

Placement, in order of effort:
1. **Resolution‑list card, per country indicator** (cheapest, highest value): when the selected or
   comparison country has a linked statement, add a small "statement" marker next to its vote
   indicator; clicking expands the statement (position badge, form badge, body/meeting, highlighted
   text, link to `docs.un.org/<meeting symbol>`). The card already shows exactly the (country, vote)
   pair the statement belongs to.
2. **Card‑level count:** "12 delegations made statements" next to the vote totals → a contestation
   signal, and a sort/filter option ("has statements").
3. **Profile → Notable Votes:** these tables list precisely the votes against the majority — where
   statements are most likely and most interesting. Add the marker per row, plus a new section
   "Statements explaining votes" with explanation rate and "voted Yes with reservations" / "dissociated"
   counts.
4. **New resolution detail page** (e.g. `/resolution?id=…`, via `register_page` like the existing
   pages): the full "Statements on the record" panel, grouped by vote, plus coverage. This is new
   surface area; worth it only if steps 1–3 prove the value. A per‑resolution vote map with statement
   markers would also live here.
- **Coverage honesty:** every panel shows which records were searched and which are missing
  ("First Committee voting meetings not yet published").
- **Copy:** "Statements on the record", "Explanation of vote", "Secretariat summary of statement";
  one info tooltip: *public statements may not reflect all considerations behind a vote*.
- Multilingual UI: statements are English only; say so.

## 7. Concerns and bottlenecks

1. **First Committee gap** (session 79): 38 of 113 recorded votes are First Committee drafts and their
   voting meetings are missing. Either wait for publication, or accept that disarmament resolutions get
   plenary‑only coverage.
2. **Explain‑once ⇒ committee summary records carry the substance** for committee‑origin votes
   (mainly Third Committee: country human‑rights situations — 15 recorded votes in session 79). Summary
   records are condensed paraphrases → lower fidelity, no quotations. Measured scale is smaller than
   feared: 30 of 113 recorded votes (§2.3).
3. **Decision granularity mismatch [verified].** `resolution_votes` has one row per (resolution,
   country) — final plenary votes only; no committee votes, no amendment or separate paragraph votes
   (`amended_draft` is set on just 4 of 20,833 resolutions). Statements frequently target those other
   decisions. UNGA‑DM models them but is not current to session 79. We need at least *labelling* of
   statement targets, possibly our own decision table later.
4. **Consensus resolutions [verified].** They *are* in the tool: `resolution_outcomes.modality` is
   `'Without a vote'` for 223 of 336 session‑79 rows, and every country gets vote code `X` for them
   (`repository.py:313`). But the card's indicator then reads **"Did not vote"**, which is misleading
   next to a dissociation or explanation of position (the country *joined* consensus). If consensus
   statements come into scope, the indicator for `modality = 'Without a vote'` should say "adopted
   without a vote" instead — a small fix that is worth doing on its own.
5. **Parser reliability at the speaker boundary** is the top correctness risk; 97–98% overall is not
   good enough for attribution to a named state. Needs targeted validation for EOV blocks.
6. **Scaling across sessions.** Session 79 is one year; the tool spans decades. Older records are
   scanned PDFs with different layouts → the layout‑based parser (bold speaker names) likely breaks;
   OCR errors in names/symbols harm linkage. Decide a target range (e.g. sessions with born‑digital PDFs
   — find out where that starts) instead of "all".
7. **Selection bias in who speaks.** Large, Western and opposing delegations explain far more often;
   small states rarely do. Aggregate views ("country X explains often") are partly about delegation size
   and resources. Avoid ranking language.
8. **Group statements.** EU / G77 / Arab Group statements represent many states; mapping to members
   is time‑varying, and members sometimes deviate in their vote. Show the group statement, don't copy it
   onto members (possible later: "member of group that made a statement", clearly separated).
9. **Human review capacity** is the real cost driver, not compute (session 79 is ~54k paragraphs; EOV
   segments likely a few thousand). Who reviews, how much per session, and is it sustainable as
   ingestion continues?
10. **LLM operational concerns** (Tier C+): API keys in the pipeline, cost, model deprecation,
    reproducibility; the pipeline repo, not the app, must own this.
11. **Terms of use.** UNDL forbids automated scraping without approval; the corpus is built from ODS PDFs
    and the MARC API. Confirm the ingestion path is acceptable and that showing full statement text (vs
    excerpts + link) is fine under UN terms.
12. **Live‑data timing.** Meeting records publish weeks to months after votes. New votes will appear in
    the tool long before statements do — the coverage state must reflect "not yet published".

13. **Widening coverage beyond the meeting records.** Explanations missing from the official record can sometimes be found elsewhere.

   **Other UN sources that widen coverage** (checked Nov 2026; moved here from the former TL;DR):

   | Source | What it adds | Caveat |
   |---|---|---|
   | **UN press releases** (press.un.org, e.g. GA/DIS/3754–3759) | Same-day write-ups of every plenary and committee meeting, including the session-79 First Committee voting meetings that are missing from our corpus. They name each speaker and summarise what they said in explanation of vote. | Not an official record; a Secretariat paraphrase like the summary records. The site blocks plain scripts, so check terms of use. |
   | **UN Transcripts** (transcripts.un.org) | Speech-recognition transcripts of UN Web TV with speaker labels and timestamps, in `.txt` / `.json`. Covers all six committees from session 80, so it is close to verbatim where the official record is only a summary, and it is available within days. | Not official, with recognition errors (e.g. draft symbols); interpretation for non-English speeches. Session-79 committees are not covered (404); session-79 plenary is. |
   | **UN Web TV video** (webtv.un.org) | Video of older meetings, including the session-79 committees. Running a speech-recognition model like Whisper ourselves could fill the gap. | Our own speech recognition plus speaker attribution: a lot of work, and the result is not an official record. |
   | **Texts published by delegations**: the UNODA documents library and Reaching Critical Will for the First Committee; mission and ministry sites (gov.uk, NZ MFAT, India's UN mission, the Russian MFA, the EU's EEAS) | The full original text of explanations of vote, often fuller than the record. Reaching Critical Will lists explanations of vote per draft for the whole 2024 First Committee. | Self-published and selective (mostly larger delegations). The written text may differ from what was actually said. Formats vary. |
   | **Committee reports** (A/79/4xx) | Probably the recorded committee votes, which would also help with concern 3 (to check). | Votes, not reasons. |

   Rule for all of them: show the source type and keep it separate from the official record. A
   delegation's own text or a press summary is still "what they said", but must be labelled as such.

## 8. Where this departs from the two research reports

- Both reports frame linkage as a **retrieval** problem. For EOVs it is mostly a **structural parsing**
  problem; retrieval is for the long tail. Starting structural gives higher precision at lower cost and
  produces the training/eval data that retrieval would later need anyway.
- `research_report_justification_extraction.md`'s full pipeline (BM25+dense+RRF+cross‑encoder+classifier+span model+verifier) is
  research‑grade. For the tool, Tier A+B deliver most of the user value with no model; Tier C uses one
  constrained LLM call with a mechanical guard instead of an LLM verifier (whose ~80% reliability per
  AttributionBench [3] is not a guard).
- `research_report_vote_motivations.md`'s vote‑prediction / covariate / causal work is a valid research programme but should never
  surface as a "reason" in the tool. If it appears at all, it belongs in the existing alignment views with
  its own labelling.
- Both reports underweight the **explain‑once convention** and **committee‑vs‑plenary** structure, which
  dominate GA coverage.
- Agreed with both: vote‑blind first pass, explicit abstention (`NO_EXPLICIT_REASON`), verbatim vs
  summary labelling, provenance on every row, pinned model versions, group‑statement flag.

## 9. Next steps (ordered, each with an exit criterion)

1. **Data reconnaissance notebook** (`notebooks/Simon/`): (recorded votes by origin — done, §2.3);
   catalogue presiding‑officer phrasings that open/close blocks in PV and in SR; inspect how amendments,
   separate votes, vote corrections and dissociations appear. *Exit:* a list of block markers with
   counts, and the §2.3 numbers.
2. **Plenary Tier A linker** for session 79. *Exit:* ≥150 hand‑checked links meeting the agreed bar.
3. **Committee Tier A linker** via `drafts` (start with Third and Fourth Committees). *Exit:* same bar on
   a committee sample; measured block‑detection quality on SR.
4. **Country mapping table** affiliation → tool codes, reviewed 100%.
5. **Tier B position rules** + consistency check; review all `differs`. *Exit:* precision bar met; list
   of systematic causes of `differs`.
6. **Coverage report:** share of (country, contested resolution) pairs with statements. *Go/no‑go* on
   building UI, and on GA vs SC priority.
7. **UI prototype** in Dash reading a local parquet (no schema change yet) to settle UX and wording.
8. **Schema agreement with `undl-ingest`**, move pipeline there; app reads new tables; decide eager vs
   lazy text loading.
9. **Tier C** prototype: vote‑blind span highlighting, substring guard, 200‑segment gold set, adversarial
   tests. *Exit:* span precision bar met → enable behind a toggle.
10. **Extend:** more sessions (decide range), SC (possibly earlier, if the step‑6 coverage report favours it), Tier D only
    if wanted and validated.

## 10. Open questions

**Product / scope**
- What is "insight" for the target user: per‑vote quotes (spotlight), or aggregate patterns per country?
  The former is reliable now; the latter needs Tier D.
- Is quoting/highlighting enough, or is a paraphrase ever required? (Recommendation: no paraphrase.)
- Should consensus‑resolution dissociations/explanations of position be in scope?
- GA first or SC first, given SC is structurally easier and higher‑coverage?
- Which sessions are the target for GA (and where do born‑digital records start)?

**Data / pipeline**
- ~~Does the DB contain consensus resolutions, committee votes, amendment/separate votes?~~ Answered
  (§7.3–7.4): consensus yes (as all‑`X`), committee/amendment/separate votes no. Remaining question:
  should `undl-ingest` add a decision‑level table, and from which source?
- `transcripts.un.org` publishes official UN meeting transcripts (it showed up while checking the
  explain‑once rule, e.g. a GA 80 Fifth Committee item). Is it an approved, more structured source than
  PDF parsing, how far back does it go, and does it cover the Security Council and the committees?
- Who owns the meeting‑record parser long term, and does it move into `undl-ingest`?
- When will First Committee PV.14–33 be published; do we wait or ship plenary‑only for disarmament?
- How are speaker boundaries validated for EOV blocks beyond the aggregate recall/precision table?
- How to represent decisions finer than "final vote" — own table, or adopt UNGA‑DM's `decision_id`
  convention for future sessions?

**Reliability / process**
- What precision bars are acceptable for each tier (proposal: country attribution ≥99%, decision/scope
  ≥97%, Tier C span precision ≥95%)?
- Who does human review and how much time per session is realistic?
- Is LLM use acceptable at all (cost, keys, data policy); if yes, open‑weight or pinned API snapshot?

**App integration**
- Lazy DB fetch of statement text from callbacks vs everything in the in‑memory snapshot?
- Which placement first (§6.3): resolution‑list markers + profile "Notable Votes" (cheap), or a new
  resolution detail page?
- Fix the "Did not vote" label for consensus resolutions independently of this feature?
- Group statements: show only on the speaker's row, or also as "member of group" on members?
- Terms of use: OK to show full statement text, or excerpts + link only?

## 11. Verification log

| Claim in first draft | Result | Evidence |
|---|---|---|
| "Explain once" rule | **Confirmed.** Explain once, in committee *or* plenary, unless the plenary vote differs | GA Rules of Procedure, Annex V (decision 34/401): https://www.un.org/en/ga/about/ropga/anx5.shtml |
| How the app declares/reads tables | **No schema in the app**; tables are read by name, listed explicitly in `_load_from_postgres` | `db.py:104`, `repository.py:204–236` |
| New tables picked up by the reloader | **Only if** the pipeline records a successful `ingestion_runs` row | `db.py:94`, `app/data.py:662` |
| Request‑time DB access | **None today**; `NullPool`, connections closed after load because of pre‑fork import | `db.py:53`, `repository.py:204` |
| Consensus resolutions in the tool | **Yes**, `modality = 'Without a vote'`, all countries coded `X` ("Did not vote" in the UI) | `repository.py:48,313`; DB: 223 of 336 in session 79 |
| Committee / amendment / separate votes in DB | **No.** Only final per‑country votes; `amended_draft` set on 4 rows | DB: `resolution_votes(undl_id, country_code, vote)` |
| Where a single resolution's votes are shown | **No detail page, no per‑resolution map.** Resolution‑list cards (per selected country), recent‑resolutions panel, profile "Notable Votes" | `resolution_list.py:32,451`, `profile_page.py:279`, `agreement_choropleth.py` |
| SC data available | **No**, GA only | DB: `source_dataset = 'GA'` for all 20,833 rows |
| Recorded votes by origin, session 79 | 113 recorded: plenary 45, C.1 38, C.3 15, C.2 8, C.4 4, C.5 3, C.6 0 | DB query on `draft` prefix (§2.3) |
| Country codes | ISO3, 202 distinct in `resolution_votes` | DB |

**Not verified** (still from memory, check before relying on it): that sponsors may not explain their
vote on their own proposal (I believe this is rule 88 for plenary and rule 128 for committees); the
exact presiding‑officer phrasings in session‑79 PV/SR (step 1 of §9); how far back born‑digital
meeting‑record PDFs go; the coverage and terms of `transcripts.un.org`.

## 12. Model options for the "reason" step (Tier C)

*Added Nov 2026. Literature claims here are from memory and marked as such; check before citing.*

### 12.1 What the task actually is

Once Tier A has linked a statement to a decision, the reason step is: **given one segment of a few
hundred words, mark which sentences justify the stated position.** That is an *extractive* task over a
short, known text. It needs no world knowledge and no generated text. Tasks of this shape (sentence
classification, span tagging) are exactly where small fine‑tuned models are competitive. Generation is
what makes large LLMs expensive and what makes them hallucinate, and this task needs neither.

Recasting it as **sentence selection** rather than free span extraction has a second benefit: the
output is a set of sentence ids, so it is verbatim by construction for every model type. The
substring guard stays as a safety check but can no longer fail in normal operation.

Labels per sentence (multi‑label, since "We abstained because the text prejudges…" is both):
`POSITION`, `REASON`, `OTHER` (thanks, procedure, description of the text, general policy). Later,
the same setup can add `TARGET` (which draft / paragraph) and the Tier D categories.

### 12.2 Is a big LLM the gold standard?

No. **The gold standard is the hand‑annotated test set**; every model, including a frontier LLM, is a
candidate measured against it. Two points from the literature (from memory):

- For classification in computational social science, zero‑shot LLMs are strong annotators but
  generally do **not** beat fine‑tuned smaller models trained on a modest labelled set (Ziems et al.
  2024, *Can LLMs transform computational social science?* [4]; Bucher & Martini 2024, *Fine‑tuned "small"
  LLMs (still) significantly outperform zero‑shot generative AI models in text classification* [5]).
- The comparable UN work in `research_report_justification_extraction.md` (Peez & Scherzinger, UNSC) [1] reaches roughly 75%
  agreement on reason categories with LLMs, with humans at κ≈0.64. That ceiling is set by how fuzzy
  the categories are, not by model size. Sentence‑level "is this a reason?" should be much easier
  than "which of 12 categories?".

Where large LLMs really do better is zero‑shot and with very little data, long or implicit reasoning
spread across paragraphs, and odd phrasing. That makes them useful as **teacher / annotator**, not
necessarily as the production model.

### 12.3 Options, from lightest to heaviest

| Option | What it is | Needs | Runs on (this laptop: RTX 3070 Ti 8 GB, 16 cores) | Strengths | Weaknesses |
|---|---|---|---|---|---|
| **Rules / lexicon** | discourse cues ("because", "since", "given that", "we cannot support … as"), objection vocabulary ("prejudges", "selective", "politicized", "country‑specific", "not in line with international law") | a cue list | CPU, instant | transparent, high precision on what it matches; also the weak labels for training | low recall; reasons often have no marker |
| **Embeddings + logistic regression** | sentence embeddings (sentence‑transformers family) + a linear classifier | ~300–500 labelled sentences | CPU | trivial to train and run; good baseline | weaker on context ("This is unacceptable." needs the previous sentence) |
| **SetFit** [6] | contrastive fine‑tuning of a sentence‑transformer with a few examples per class | tens of examples per class | GPU minutes, CPU inference | strong with very few labels; ideal for bootstrapping | ceiling below full fine‑tuning |
| **Zero‑shot NLI** [7] | an MNLI‑trained DeBERTa/BART scoring "This sentence explains why the delegation opposed the text" | none | CPU/GPU | no training at all | mediocre precision; good only as a candidate filter |
| **Fine‑tuned encoder** (recommended production candidate) | DeBERTa‑v3 (base/large) [8] or ModernBERT‑base, sentence classification [9] with the previous/next sentence as context; XLM‑R if originals [10] in other languages are added later | ~1,500–3,000 labelled sentences (gold + corrected silver) | fine‑tune base on the 8 GB GPU in well under an hour; inference on CPU, milliseconds per sentence | deterministic, calibrated scores (pick the threshold for the precision bar), free re‑runs over all sessions, nothing leaves the machine | needs labelled data; sentence granularity; must cover both verbatim and summary‑record style |
| **Local open‑weight LLM** | a 7–9B instruct model (Qwen, Llama, Gemma, Mistral families; check current releases) 4‑bit quantised via llama.cpp / Ollama, constrained JSON output listing sentence ids | prompt + a few examples | fits in 8 GB; a 14B model does not fit fully and becomes slow | no training data needed; pinnable weights, so reproducible; no data leaves the machine | weaker than frontier models on subtle cases; slower (est. a few seconds per segment, so hours per session, which is fine offline) |
| **Cloud frontier LLM** | API call per segment, same constrained output | API key, budget | n/a | best zero‑shot quality | dependence, model deprecation, data policy |

On cloud cost: the pipeline is an offline batch, not a per‑user query, so it runs once per segment
when a record is published, not "all the time". Session 79 is likely a few thousand linked segments,
i.e. a few million input tokens. Check current pricing before deciding, but the running cost is
probably not the main argument; reproducibility, deprecation and dependence are.

### 12.4 Recommended path: LLM as teacher, small model as worker

1. **Define "reason" and pilot it.** Two annotators label ~50 segments at sentence level. If they
   don't agree well, fix the guideline first; no model will be reliably right on a definition humans
   disagree on.
2. **Gold set:** ~300–500 segments, double‑annotated, stratified by body, verbatim vs summary, and
   statement type. Never used for training.
3. **Silver set:** pre‑label a few thousand segments with the rules plus one LLM (a local model, or a
   single one‑off cloud run, which is easy to justify because it is done once, not continuously).
   Hand‑correct a sample to estimate the silver noise.
4. **Train** a fine‑tuned encoder (DeBERTa‑v3‑base or ModernBERT‑base) on silver + corrected
   sentences; SetFit as a quick first version while labels are few.
5. **Compare on the gold set:** rules, encoder, local LLM, cloud LLM (if used), all with the vote
   hidden. Report precision at the threshold that matters, by body and by verbatim vs summary.
6. **Pick the cheapest model that meets the bar.** If the encoder meets it, production is a small
   local model with no API at all. If not, try a local LLM; if only the cloud model meets it, that is a
   measured reason to pay for it.
7. **Disagreement as a review queue:** where the encoder and the LLM disagree, send the segment to
   human review. That is a cheap way to find hard cases and grow the gold set.

### 12.5 Things that will decide quality more than the choice of model

- **Linkage and speaker attribution** (Tier A). A perfect reason model on a wrongly attributed speech is
  still wrong.
- **Summary vs verbatim style.** Third‑person Secretariat summaries read very differently; train on
  both or calibrate separately.
- **Reasons spanning several sentences** and reasons placed in the position sentence itself. Using
  neighbouring sentences as context, plus multi‑label output, covers most of this.
- **Multi‑draft speeches.** A reason about draft III inside a speech linked to drafts I–V. That is
  the `TARGET` problem, and it is shared by every model type.
- **Drift across decades.** A model trained on session 79 needs a fresh gold sample before it is
  trusted on older sessions.

## Sources

*Added Nov 2026: papers named in the text, numbered in order of first mention. † = best guess from context. Check before citing.*

[1] Peez & Scherzinger — P5 stance on UN sanctions in UNSC debates 1992–2023, measured with GPT-4o mini (working paper, Jan 2025; exact title not recovered, the plan dates it 2026). https://ecpr.eu/Events/Event/PaperDetails/81482

[2] Sundström, Lundgren & Klamberg — Debating Threats in the UNSC: A New Dataset on Explanations of Votes 1989–2019 (International Studies Perspectives 27(1), 2026). https://doi.org/10.1093/isp/ekaf010

[3] Li, Yue, Liao & Sun — AttributionBench: How Hard is Automatic Attribution Evaluation? (Findings of ACL 2024). https://aclanthology.org/2024.findings-acl.886

[4] Ziems et al. — Can Large Language Models Transform Computational Social Science? (Computational Linguistics 50(1), 2024). https://arxiv.org/abs/2305.03514

[5] Bucher & Martini — Fine-Tuned 'Small' LLMs (Still) Significantly Outperform Zero-Shot Generative AI Models in Text Classification (arXiv 2406.08660, 2024). https://arxiv.org/abs/2406.08660

[6] Tunstall et al. — Efficient Few-Shot Learning Without Prompts (SetFit; arXiv 2209.11055, 2022). https://arxiv.org/abs/2209.11055

[7] Yin, Hay & Roth — Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment Approach (EMNLP-IJCNLP 2019). https://aclanthology.org/D19-1404

[8] He, Gao & Chen — DeBERTaV3: Improving DeBERTa Using ELECTRA-Style Pre-Training. https://arxiv.org/abs/2111.09543

[9] Warner et al. — Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT). https://arxiv.org/abs/2412.13663

[10] Conneau et al. — Unsupervised Cross-lingual Representation Learning at Scale (XLM-R; ACL 2020). https://aclanthology.org/2020.acl-main.747
