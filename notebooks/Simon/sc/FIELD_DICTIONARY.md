# SC field dictionary

*7 Dec 2026. SC only, years 80 and 81. Section 1 (the four documents) and the merge status
in section 0 are generated from `schema.py` by `python -m sc.schema`; the rest is written by hand.*

Where each field comes from (MARC tag or PDF step): `ingest/SOURCES.md`. Meaning of the `issues`
codes and of the `sc.check` codes: `ingest/SOURCES.md`, sections "Cross-checks" and "`sc.check`".

**How to read the types.** TypeScript style, as in the team's data-layer plan. `T | null`: the field exists and can be
null. `field?`: the key can be missing. `ISO3`: three-letter country code. `Date`: a BSON date
(dates are midnight UTC).

## 0. Collections and keys

All data is in MongoDB (`db.py`). **Documents** are the collections of the team's data-layer plan; MongoDB
checks them with the validators from `schema.py`. **Pipeline data** (prefix `sc_`) is the SC jobs'
own: caches of a source keep the source's names (rule T1).

| Collection | One document is | Count | `_id` | Kind |
|---|---|---|---|---|
| `meetings` | one meeting record | 521 | ODS symbol | document |
| `vote_events` | one vote in a meeting (draft, amendment, procedural), votes inside | 92 | `<meeting>#v<seq>` | document |
| `statements` | one speaker turn, sentences, links, stated votes and reason scores inside | 14,503 | `<meeting>#s<seq>` | document |
| `resolutions` (SC rows) | one SC resolution (catalogue voting data) | 72 | `undl_id` | document |
| `sc_meeting_pages` | the PDF text of one meeting, by page, and the margin log | 516 | symbol | pipeline |
| `sc_meeting_paragraphs` | one paragraph of a record | 99,729 | `<symbol>#p<para>` | pipeline |
| `sc_catalog_drafts` | one draft or amendment (B02) | 85 | `undl_id` | pipeline (cache) |
| `sc_catalog_votes` | one voting record (B23) | 73 | `undl_id` | pipeline (cache) |
| `sc_catalog_speeches` | one speaker at one meeting (B22) | 8,653 | `undl_id` | pipeline (cache) |
| `sc_marc_records` | the full MARC record of one draft or vote, unchanged | 158 | `undl_id` | pipeline (cache) |
| `sc_country_names` | one printed country name and its ISO3 code (reviewed by hand) | 194 | the name | pipeline |
| `sc_reason_sentences` | one sentence of a linked member statement, in one frozen version | 9,842 (v1) | `v<version>/<sentence_id>` | pipeline (frozen) |
| `sc_reason_versions` | the manifest of one frozen version | 1 | version | pipeline |
| `sc_reason_labels` | one label of one sentence, in one label set | 7,392 | `<label_set>/<sentence_id>` | pipeline |
| `sc_reason_runs` | one model run: config, metrics, dev predictions | 10 | run | pipeline |
| `sc_job_runs` | the last finished run of one job: `finished_at`, `counts` | 8 | job name | pipeline (`db.job_done`) |
| `sc_check_findings` | one finding of the last `sc.check` run | 548 | `<code>\|<collection>\|<doc_id>\|<n>` | pipeline (`check.py`) |
| `sc_check_runs` | the counts per code of one `sc.check` run | — | run time (ISO) | pipeline (`check.py`) |

Counts of 7 Dec 2026. Files (not data): PDFs, model weights, Label Studio and subagent files,
backups (`backup/<time>/<collection>.jsonl`, from `python -m sc.db backup`), and the reports
`count_report.md`, `links_review.csv`, `positions_review.md`, `check_report.md`,
`check_findings.csv` (in `data/sc_meeting_records/`).

**Who writes what.** Each job writes only its own fields (`$set`), so the jobs do not overwrite
each other:

| Document | Fields | Written by |
|---|---|---|
| `meetings` | catalogue and download fields, `sources` | `fetch.py` |
| `meetings` | `members`, `agenda_items`, `n_statements` | `statements.py` |
| `vote_events`, `resolutions` | all | `count.py` |
| `statements` | all but the ones below; an unchanged statement keeps them, a changed one is replaced | `statements.py` |
| `statements` | `derived.links`, `derived.links_at`, `sentences[].mentions` | `links.py` |
| `statements` | `sentences[].stated_votes`, `derived.stated_votes_at` | `positions.py` |
| `statements` | `sentences[].reason_score`, `derived.reason_run` | `reason/train.py predict` |
| `sc_meeting_pages`, `sc_meeting_paragraphs` | all | `paragraphs.py` |
| `sc_catalog_*`, `sc_marc_records` | all; a run replaces only the `council_year`s it reads | `catalog.py` |
| `sc_country_names` | all; rows with `reviewed: true` are kept as they are | `countries.py` (a person reviews) |
| `sc_reason_sentences`, `sc_reason_versions` | all, once per version (then frozen) | `reason/sentences.py` |
| `sc_reason_labels` | all; a re-import can add labels, never delete them | `reason/labelstudio.py` |
| `sc_job_runs` | one row per job | every job (`db.job_done`) |
| `sc_check_findings`, `sc_check_runs` | all | `check.py` (reads all other collections, writes none) |

**Joins.**

```
meetings._id ── vote_events.meeting ── statements.meeting ── sc_meeting_paragraphs.symbol
vote_events._id ── statements.derived.links[].vote_event_id ── statements.sentences[].stated_votes[].vote_event_id
vote_events._id ── resolutions.vote_event_id          vote_events.undl_id ── sc_catalog_votes._id ── resolutions._id
vote_events.draft ── sc_catalog_drafts.draft          statements.speaker.affiliation ── meetings.members[]
sentence_id = statements._id + ":" + index in statements.sentences
```

**Vote codes.** `Y` yes, `N` no, `A` abstain, `X` did not vote (the Library's codes). A stated vote can
also be `not_Y` (against or abstained).

<!-- generated by `python -m sc.schema` (merge status): begin. Do not edit. -->

**Merge status** (`vote_events.merge`). Four fields of a vote event can come from both the catalogue and the record (PDF). `merge.<field>` says how count.py chose the value. Null: neither source gives a value.

| Status | Meaning |
|---|---|
| `same` | Both sources give the same value. |
| `catalogue_only` | Only the catalogue gives a value. |
| `record_only` | Only the record (PDF) gives a value; it fills the gap. |
| `record_wins` | The values differ; a rule keeps the record's value. |
| `catalogue_wins` | The values differ; a rule keeps the catalogue's value. |
| `unresolved` | The values differ and no rule decides; the catalogue's value stays until a person decides (`sc.check`: `merge_unresolved`, error). |

| Field | Rule when the values differ |
|---|---|
| `votes` | The source whose totals equal the President's announced result wins (`matches_announced`); both or neither: `unresolved`. The totals and `vetoed_by` are counted from the votes that are kept. |
| `outcome` | The record wins, because the President announces the result (`president_announced`; `under_9_votes`: the catalogue also marks a veto when the draft had fewer than 9 votes in favour, S/2026/870). Only the catalogue's veto marker (089 $a) is compared. |
| `event_type` | The catalogue wins (`catalogue_title`: its 245 $a title). |
| `resolution` | No rule: two different numbers are `unresolved`. |

A status `*_wins` or `unresolved` adds an issue `<field>_differ(s)` on the event: `kept=record|catalogue rule=… record=… catalogue=…`. More: `ingest/SOURCES.md`, "Merge status".

<!-- generated (merge status): end -->

**Computed on read, not stored** (rule T10): the Council year (from `date`; 80 = 2025), whether a
speaker is a Council member (`speaker.affiliation` in `meetings.members`), whether a statement is
for a group (`speaker.on_behalf_of` not null), the recorded vote of a speaker
(`vote_events.votes`), stated vs recorded vote, counts of statements around a vote (they are in
`count_report.md`), `permanent_member` (the five permanent members are a fixed list), country names
(`member_states`).

## 1. Documents

<!-- generated by `python -m sc.schema`: begin. Do not edit by hand. -->

### Overview

Each block: the document of one collection, then the types inside it that an earlier block does not have. The comment is the first sentence of the description in the tables below.

```tsx
type Vote = "Y" | "N" | "A" | "X"  // yes / no / abstention / non-voting (the Library's codes)
type MergeStatus =                 // how count.py chose a value that both sources can give
  | "same"                         // Both sources give the same value
  | "catalogue_only"               // Only the catalogue gives a value
  | "record_only"                  // Only the record (PDF) gives a value; it fills the gap
  | "record_wins"                  // The values differ; a rule keeps the record's value
  | "catalogue_wins"               // The values differ; a rule keeps the catalogue's value
  | "unresolved"                   // The values differ and no rule decides; the catalogue's value stays until a person decides (`sc.check`: `merge_unresolved`, error)
```

**`meetings`**: One meeting record (`S/PV`).

```tsx
type Meeting = {
  _id: string                      // ODS symbol: `S/PV.9908(Resumption1)`
  source_dataset: "SC"
  body: "SC"
  session: null                    // The SC has no session
  meeting_number: number
  resumption: number | null        // 1 for `S/PV.9908(Resumption1)` (new)
  date: Date
  title: string                    // Catalogue title
  record_type: "PV"
  meeting_type: "public" | "private" | null // private = the record is a communiqué (new)
  members?: ISO3[]                 // Council members, from the cover page (new)
  agenda_items: AgendaItem[]       // From the headings of the record, in order
  issues: Issue[]                  // `pdf_missing`, `pdf_error` (fetch.py) (new)
  n_statements: number
  source_used: "ods"
  sources: Sources
  source_updated_at: Date | null   // The brief MARC search result has no `updated`, so null for now
  inserted_at?: Date               // Set on the first insert only
}

type AgendaItem = {
  number: null                     // The SC record does not number its agenda items
  title: string                    // A heading of the record
}

type CatalogueSource = {
  undl_id: string
  symbol: string                   // Catalogue form: `S/PV.9908 (Resumption 1)`
}

type Issue = {
  code: string                     // snake_case code, e.g. `totals_mismatch` (list in ingest/SOURCES.md)
  detail: string | null            // The data of the check, e.g. `announced=(13, 0, 2) votes=(12, 0, 3)`
}

type OdsSource = {
  symbol: string                   // ODS form: `S/PV.9908(Resumption1)`
  available: boolean               // The PDF is published
  status: "downloaded" | "missing" | "error" // Result of the last download (new)
  n_pages?: number                 // new
  text_sha256?: string             // Hash of the PDF text (new)
  provisional?: boolean            // Page 1 says "provisional" (new)
  downloaded_at?: Date             // new
  checked_at?: Date                // Last time the PDF was compared with ODS (new)
  error?: string                   // The HTTP error when status = error (new)
}

type Sources = {
  ods: OdsSource
  catalogue: CatalogueSource
}
```

**`vote_events`**: One vote taken in a meeting: a draft, an amendment or a procedural motion.

```tsx
type VoteEvent = {
  _id: string                      // `S/PV.9866#v2`: meeting + order of the vote
  source_dataset: "SC"
  body: "SC"
  session: null
  meeting: string                  // -> meetings._id
  seq: number                      // Order of the vote in the meeting (1-based)
  date: Date
  event_type: "draft" | "amendment" | "procedural" | "other" // other = the record parser could not tell (none in years 80–81)
  draft: string | null             // Symbol put to the vote
  amended_draft: string | null     // Amendment: the draft it changes
  resolution: string | null        // -> resolutions.resolution, if adopted
  undl_id: string | null           // Catalogue voting record (B23)
  outcome: "adopted" | "failed" | "vetoed"
  title: string | null             // SC dataset `description` of the draft (239 $a)
  agenda_title: string | null      // SC dataset `agenda` (991 $c)
  modality: "Vote, recorded" | "Vote, non-recorded" | "Without a vote" // The GA job's values (schema.sql)
  vote_note: string | null         // Catalogue text only (996 $a or the draft's 515 $a)
  total_yes: number | null         // Null when no vote was taken (also for the other totals)
  total_no: number | null
  total_abstentions: number | null
  total_non_voting: number | null
  total_ms: number | null
  votes: Record<ISO3, Vote>        // Council member -> vote
  vote_source: "catalogue" | "record" // catalogue = voting data (B23); record = roll call in the PDF
  merge: EventMerge                // Which source gave `votes`, `outcome`, `event_type` and `resolution` (new)
  vetoed_by: ISO3[]                // Permanent members that voted no on a vetoed text
  cluster: string                  // `S/PV.9866#c1`: votes with no speaker in between
  position: Position               // President's call to vote … announced result
  before_announced: boolean        // The President announced "statements before the voting"
  issues: Issue[]
  evidence: EventEvidence
  derived?: EventDerived
  source_updated_at: Date | null   // MARC `updated` of the voting record; null without one
  inserted_at?: Date
}

type EventDerived = {
  sponsors?: Sponsor[]
  sponsors_from?: Date             // MARC `updated` of the draft record the sponsors come from
}

type EventEvidence = {
  record_event_type: "draft" | "amendment" | "procedural" | "other" // The type the record parser found
  announced: number[] | null       // [yes, no, abstentions] as the President announced them
  roll_call: RollCallList[]        // The roll call of the record
}

type EventMerge = {
  votes: MergeStatus | null        // Rule: the source whose totals equal the President's announced result wins (`matches_announced`); both or neither: `unresolved`
  outcome: MergeStatus             // Rule: the record wins, because the President announces the result (`president_announced`; `under_9_votes`: the catalogue also marks a veto when the draft had fewer than 9 votes in favour, S/2026/870)
  event_type: MergeStatus          // Rule: the catalogue wins (`catalogue_title`: its 245 $a title)
  resolution: MergeStatus | null   // No rule: two different numbers are `unresolved`
}

type Position = {
  page: number                     // PDF page of the first paragraph (1-based)
  paragraph: number                // First paragraph (`meeting_paragraphs.para`)
  last_paragraph: number           // Last paragraph
}

type RollCallList = {
  label: string                    // The label in lower case: `in favour`, `against`, `abstaining`, …
  names: string[]                  // Country names as printed, in order
}

type Sponsor = {
  sponsor: string | null           // Name as catalogued (710 $a)
  country_code: ISO3 | null
  sponsor_type: "state" | "observer" | "un_body" | "group" | null
  sponsor_kind: "original" | "additional" | null
  source_field: "710" | "710_add" | "515" | "500" | "245c" | null
  draft_symbol: string | null
  draft_undl_id: string | null
  link_method: "forward" | "reverse" | null
  note: string | null
}
```

**`statements`**: One speaker turn, a run of the President's remarks, or the President's national statement, with its sentences.

```tsx
type Statement = {
  _id: string                      // `S/PV.9866#s7`
  source_dataset: "SC"
  body: "SC"
  session: null
  meeting: string                  // -> meetings._id
  date: Date
  seq: number
  speaker: Speaker
  agenda_item: string | null       // Last heading above the turn
  speech_type: null                // The SC record does not label the speech type
  position: Position
  source: "ods"
  provisional: boolean | null      // Copy of the record flag
  record_sha256: string | null     // = meetings.sources.ods.text_sha256
  text_sha256: string              // Hash of the statement text (paragraphs joined by a blank line, label included)
  splitter_version: string         // The sentences are valid for this version only
  n_words: number                  // Words in the sentences
  sentences: Sentence[]
  issues: Issue[]                  // new
  derived?: StatementDerived
  inserted_at?: Date
}

type Link = {
  symbol: string | null            // Draft put to the vote
  kind: "draft" | "resolution"
  resolution: string | null
  vote_event_id: string            // -> vote_events._id (new)
  timing: "before_vote" | "after_vote" // new
  scope: "single" | "cluster"      // cluster = the block covers several votes (new)
  method: "vote_adjacent"          // The statement is in the block before or after the vote
  score: number | null             // Null for rule-based links
}

type ReasonRun = {
  run: string                      // `A25-e20-s3`
  split: "train" | "dev" | "test"  // The split of the frozen table the statement is in (new)
  model: string
  threshold: number
  splitter_version: string
  text_sha256: string              // Statement text that was scored
  scored_at: Date
}

type Sentence = {
  text: string                     // As cut by splitter.py
  para: number                     // Paragraph index after the splitter joins broken paragraphs
  formula?: boolean                // "I thank …"
  mentions?: string[]              // Draft or resolution symbols named in the sentence (links.py)
  stated_votes?: StatedVote[]      // positions.py
  reason_score?: number            // Reason model; run in derived.reason_run
}

type Speaker = {
  name: string                     // As printed: "The President", "Mr. Bonnafont" (new)
  label: string | null             // Text before the first sentence: "Mr. Fu Cong (China) (spoke in Chinese):" (new)
  affiliation: ISO3 | null         // States (and observer States) only
  entity: string | null            // Non-states: "European Union"
  affiliation_as_printed: string | null // For the review of sc_country_names (new)
  affiliation_source: "heading" | "cover" | "floor" | "national_statement" | null // Where the country comes from: the speaker heading "(France)", the cover page (same surname), the President's words before the speaker ("the representative of Egypt"), or the President's own national statement (new)
  role: "member_state" | "observer" | "chair" | "secretariat" | "briefer"
  national_capacity: boolean       // The President speaks for their own country (new)
  function: string | null
  on_behalf_of: string | null      // The group the speaker may speak for (a guess, listed as issue `group_tag`)
  on_behalf_of_source: "text" | "index" | null // new
  spoke_in: string | null          // Language name: "Korean"
  spoke_in_note: string | null     // "English text provided by the delegation" (new)
}

type StatedVote = {
  vote_event_id: string            // -> vote_events._id
  vote: "Y" | "N" | "A" | "not_Y"  // not_Y = against or abstained
  intended: boolean                // Future form, before the vote
  ambiguous: boolean               // About one of several amendments, not clear which
}

type StatementDerived = {
  links?: Link[]
  links_at?: Date
  stated_votes_at?: Date           // When sentences[].stated_votes was written
  reason_run?: ReasonRun
}
```

**`resolutions`**: SC rows of Janic's `resolutions` collection, from catalogue voting data (B23).

```tsx
type Resolution = {
  _id: string                      // UNDL record id of the voting data
  source_dataset: "SC"
  resolution: string
  title: string | null             // SC dataset `description` (245 $a)
  title_md5: string | null
  date: Date
  session: null
  session_label: null
  modality: "Vote, recorded" | "Vote, non-recorded" | "Without a vote"
  meeting: string | null
  draft: string | null
  committee_report: null
  amended_draft: null
  related_documents: null
  agenda_title: string | null      // SC dataset `agenda` (991 $c)
  subjects: null                   // Not filled until the 650 terms are checked
  subject_strings: null
  vote_note: string | null
  total_yes: number | null
  total_no: number | null
  total_abstentions: number | null
  total_non_voting: number | null
  total_ms: number | null          // The totals of the vote event if there is one (they can differ from the catalogue's 996 when the record wins, see `vote_events.merge`); else the catalogue's 996
  votes?: Record<ISO3, Vote>       // Missing when a vote event holds the votes (D4)
  vote_event_id: string | null     // -> vote_events._id (new)
  issues: Issue[]                  // `no_vote_event`: the meeting record is not parsed (count.py) (new)
  source_updated_at: Date
  inserted_at?: Date
}
```

### `meetings`

#### `Meeting`

One meeting record (`S/PV`). Collection `meetings`.

| Field | Type | Description |
|---|---|---|
| `_id` | `string` | ODS symbol: `S/PV.9908(Resumption1)`. |
| `source_dataset` | `"SC"` |  |
| `body` | `"SC"` |  |
| `session` | `null` | The SC has no session. The Council year comes from `date`. |
| `meeting_number` | `number` |  |
| `resumption` | `number \| null` | New. 1 for `S/PV.9908(Resumption1)`. |
| `date` | `Date` |  |
| `title` | `string` | Catalogue title. |
| `record_type` | `"PV"` |  |
| `meeting_type` | `"public" \| "private" \| null` | New. private = the record is a communiqué. Null while the PDF is missing. |
| `members?` | `ISO3[]` | New. Council members, from the cover page. Missing while the PDF is missing. |
| `agenda_items` | `AgendaItem[]` | From the headings of the record, in order. |
| `issues` | `Issue[]` | New. `pdf_missing`, `pdf_error` (fetch.py). |
| `n_statements` | `number` |  |
| `source_used` | `"ods"` |  |
| `sources` | `Sources` |  |
| `source_updated_at` | `Date \| null` | The brief MARC search result has no `updated`, so null for now. |
| `inserted_at?` | `Date` | Set on the first insert only. |

#### `AgendaItem`

| Field | Type | Description |
|---|---|---|
| `number` | `null` | The SC record does not number its agenda items. |
| `title` | `string` | A heading of the record. |

#### `CatalogueSource`

The meeting record in the UN library catalogue (MARC). New.

| Field | Type | Description |
|---|---|---|
| `undl_id` | `string` |  |
| `symbol` | `string` | Catalogue form: `S/PV.9908 (Resumption 1)`. |

#### `Issue`

A failed check on a document.

| Field | Type | Description |
|---|---|---|
| `code` | `string` | snake_case code, e.g. `totals_mismatch` (list in ingest/SOURCES.md). |
| `detail` | `string \| null` | The data of the check, e.g. `announced=(13, 0, 2) votes=(12, 0, 3)`. |

#### `OdsSource`

The English PDF on documents.un.org (ODS). The PDF fields are missing until downloaded.

| Field | Type | Description |
|---|---|---|
| `symbol` | `string` | ODS form: `S/PV.9908(Resumption1)`. |
| `available` | `boolean` | The PDF is published. |
| `status` | `"downloaded" \| "missing" \| "error"` | New. Result of the last download. |
| `n_pages?` | `number` | New. |
| `text_sha256?` | `string` | New. Hash of the PDF text. A new hash = a corrected record: replace its statements. |
| `provisional?` | `boolean` | New. Page 1 says "provisional". True for 513 of 516 (Dec 2026). Do not show to users. |
| `downloaded_at?` | `Date` | New. |
| `checked_at?` | `Date` | New. Last time the PDF was compared with ODS. |
| `error?` | `string` | New. The HTTP error when status = error. |

#### `Sources`

| Field | Type | Description |
|---|---|---|
| `ods` | `OdsSource` |  |
| `catalogue` | `CatalogueSource` |  |

### `vote_events`

#### `VoteEvent`

One vote taken in a meeting: a draft, an amendment or a procedural motion. Collection `vote_events` (new). Same fields as `resolutions` where the meaning is the same.

| Field | Type | Description |
|---|---|---|
| `_id` | `string` | `S/PV.9866#v2`: meeting + order of the vote. |
| `source_dataset` | `"SC"` |  |
| `body` | `"SC"` |  |
| `session` | `null` |  |
| `meeting` | `string` | -> meetings._id |
| `seq` | `number` | Order of the vote in the meeting (1-based). |
| `date` | `Date` |  |
| `event_type` | `"draft" \| "amendment" \| "procedural" \| "other"` | other = the record parser could not tell (none in years 80–81). |
| `draft` | `string \| null` | Symbol put to the vote. Null for some procedural votes. |
| `amended_draft` | `string \| null` | Amendment: the draft it changes. |
| `resolution` | `string \| null` | -> resolutions.resolution, if adopted. |
| `undl_id` | `string \| null` | Catalogue voting record (B23). Null when the catalogue has none. |
| `outcome` | `"adopted" \| "failed" \| "vetoed"` |  |
| `title` | `string \| null` | SC dataset `description` of the draft (239 $a). |
| `agenda_title` | `string \| null` | SC dataset `agenda` (991 $c). |
| `modality` | `"Vote, recorded" \| "Vote, non-recorded" \| "Without a vote"` | The GA job's values (schema.sql). |
| `vote_note` | `string \| null` | Catalogue text only (996 $a or the draft's 515 $a). Never made by the pipeline. |
| `total_yes` | `number \| null` | Null when no vote was taken (also for the other totals). |
| `total_no` | `number \| null` |  |
| `total_abstentions` | `number \| null` |  |
| `total_non_voting` | `number \| null` |  |
| `total_ms` | `number \| null` |  |
| `votes` | `Record<ISO3, "Y" \| "N" \| "A" \| "X">` | Council member -> vote. |
| `vote_source` | `"catalogue" \| "record"` | catalogue = voting data (B23); record = roll call in the PDF. |
| `merge` | `EventMerge` | New. Which source gave `votes`, `outcome`, `event_type` and `resolution`. |
| `vetoed_by` | `ISO3[]` | Permanent members that voted no on a vetoed text. |
| `cluster` | `string` | `S/PV.9866#c1`: votes with no speaker in between. |
| `position` | `Position` | President's call to vote … announced result. |
| `before_announced` | `boolean` | The President announced "statements before the voting". |
| `issues` | `Issue[]` |  |
| `evidence` | `EventEvidence` |  |
| `derived?` | `EventDerived` |  |
| `source_updated_at` | `Date \| null` | MARC `updated` of the voting record; null without one. |
| `inserted_at?` | `Date` |  |

#### `EventDerived`

| Field | Type | Description |
|---|---|---|
| `sponsors?` | `Sponsor[]` |  |
| `sponsors_from?` | `Date` | MARC `updated` of the draft record the sponsors come from. |

#### `EventEvidence`

What the record printed, kept so that `sc.check` can compare it again with the stored values without the parser. New. Written by count.py, read only by checks.

| Field | Type | Description |
|---|---|---|
| `record_event_type` | `"draft" \| "amendment" \| "procedural" \| "other"` | The type the record parser found. `event_type` takes the catalogue's type if it has one. |
| `announced` | `number[] \| null` | [yes, no, abstentions] as the President announced them. Null when the record gives none. |
| `roll_call` | `RollCallList[]` | The roll call of the record. Kept also when the catalogue votes are stored in `votes`. |

#### `EventMerge`

How count.py chose the value of each field that both the catalogue and the record (PDF) can give. New. Null: neither source gives a value. The statuses: FIELD_DICTIONARY.md section 0, "Merge status". A status `*_wins` or `unresolved` adds an issue `<field>_differ(s)` on the event, with the detail `kept=record|catalogue rule=… record=… catalogue=…`.

| Field | Type | Description |
|---|---|---|
| `votes` | `"same" \| "catalogue_only" \| "record_only" \| "record_wins" \| "catalogue_wins" \| "unresolved" \| null` | Rule: the source whose totals equal the President's announced result wins (`matches_announced`); both or neither: `unresolved`. The totals and `vetoed_by` are counted from the votes that are kept. |
| `outcome` | `"same" \| "catalogue_only" \| "record_only" \| "record_wins" \| "catalogue_wins" \| "unresolved"` | Rule: the record wins, because the President announces the result (`president_announced`; `under_9_votes`: the catalogue also marks a veto when the draft had fewer than 9 votes in favour, S/2026/870). Only the catalogue's veto marker (089 $a) is compared. |
| `event_type` | `"same" \| "catalogue_only" \| "record_only" \| "record_wins" \| "catalogue_wins" \| "unresolved"` | Rule: the catalogue wins (`catalogue_title`: its 245 $a title). |
| `resolution` | `"same" \| "catalogue_only" \| "record_only" \| "record_wins" \| "catalogue_wins" \| "unresolved" \| null` | No rule: two different numbers are `unresolved`. |

#### `Position`

A place in the meeting record (Janic: `{ page, paragraph }`).

| Field | Type | Description |
|---|---|---|
| `page` | `number` | PDF page of the first paragraph (1-based). |
| `paragraph` | `number` | First paragraph (`meeting_paragraphs.para`). |
| `last_paragraph` | `number` | Last paragraph. New. |

#### `RollCallList`

One list of the roll call, as printed.

| Field | Type | Description |
|---|---|---|
| `label` | `string` | The label in lower case: `in favour`, `against`, `abstaining`, … |
| `names` | `string[]` | Country names as printed, in order. Empty for "None". |

#### `Sponsor`

Janic's Sponsor type. `country_code` stays null until the GA sponsor matching runs.

| Field | Type | Description |
|---|---|---|
| `sponsor` | `string \| null` | Name as catalogued (710 $a). |
| `country_code` | `ISO3 \| null` |  |
| `sponsor_type` | `"state" \| "observer" \| "un_body" \| "group" \| null` |  |
| `sponsor_kind` | `"original" \| "additional" \| null` |  |
| `source_field` | `"710" \| "710_add" \| "515" \| "500" \| "245c" \| null` |  |
| `draft_symbol` | `string \| null` |  |
| `draft_undl_id` | `string \| null` |  |
| `link_method` | `"forward" \| "reverse" \| null` |  |
| `note` | `string \| null` |  |

### `statements`

#### `Statement`

One speaker turn, a run of the President's remarks, or the President's national statement, with its sentences. Collection `statements`.

| Field | Type | Description |
|---|---|---|
| `_id` | `string` | `S/PV.9866#s7` |
| `source_dataset` | `"SC"` |  |
| `body` | `"SC"` |  |
| `session` | `null` |  |
| `meeting` | `string` | -> meetings._id |
| `date` | `Date` |  |
| `seq` | `number` |  |
| `speaker` | `Speaker` |  |
| `agenda_item` | `string \| null` | Last heading above the turn. |
| `speech_type` | `null` | The SC record does not label the speech type. |
| `position` | `Position` |  |
| `source` | `"ods"` |  |
| `provisional` | `boolean \| null` | Copy of the record flag. |
| `record_sha256` | `string \| null` | = meetings.sources.ods.text_sha256 |
| `text_sha256` | `string` | Hash of the statement text (paragraphs joined by a blank line, label included). |
| `splitter_version` | `string` | The sentences are valid for this version only. |
| `n_words` | `number` | Words in the sentences. |
| `sentences` | `Sentence[]` |  |
| `issues` | `Issue[]` | New. |
| `derived?` | `StatementDerived` |  |
| `inserted_at?` | `Date` |  |

#### `Link`

Janic's Link, plus the vote event.

| Field | Type | Description |
|---|---|---|
| `symbol` | `string \| null` | Draft put to the vote. |
| `kind` | `"draft" \| "resolution"` |  |
| `resolution` | `string \| null` |  |
| `vote_event_id` | `string` | New. -> vote_events._id |
| `timing` | `"before_vote" \| "after_vote"` | New. |
| `scope` | `"single" \| "cluster"` | New. cluster = the block covers several votes. |
| `method` | `"vote_adjacent"` | The statement is in the block before or after the vote. |
| `score` | `number \| null` | Null for rule-based links. |

#### `ReasonRun`

The reason-model run that wrote sentences[].reason_score. Same idea as Janic's KeywordRun.

| Field | Type | Description |
|---|---|---|
| `run` | `string` | `A25-e20-s3` |
| `split` | `"train" \| "dev" \| "test"` | New. The split of the frozen table the statement is in. |
| `model` | `string` |  |
| `threshold` | `number` |  |
| `splitter_version` | `string` |  |
| `text_sha256` | `string` | Statement text that was scored. |
| `scored_at` | `Date` |  |

#### `Sentence`

Array index = k; sentence_id = `<statement _id>:<k>`.

| Field | Type | Description |
|---|---|---|
| `text` | `string` | As cut by splitter.py. A sentence across a page break keeps its blank line. |
| `para` | `number` | Paragraph index after the splitter joins broken paragraphs. |
| `formula?` | `boolean` | "I thank …". Written by a later job. |
| `mentions?` | `string[]` | Draft or resolution symbols named in the sentence (links.py). |
| `stated_votes?` | `StatedVote[]` | positions.py. |
| `reason_score?` | `number` | Reason model; run in derived.reason_run. |

#### `Speaker`

| Field | Type | Description |
|---|---|---|
| `name` | `string` | New. As printed: "The President", "Mr. Bonnafont". |
| `label` | `string \| null` | New. Text before the first sentence: "Mr. Fu Cong (China) (spoke in Chinese):". |
| `affiliation` | `ISO3 \| null` | States (and observer States) only. |
| `entity` | `string \| null` | Non-states: "European Union". |
| `affiliation_as_printed` | `string \| null` | New. For the review of sc_country_names. |
| `affiliation_source` | `"heading" \| "cover" \| "floor" \| "national_statement" \| null` | New. Where the country comes from: the speaker heading "(France)", the cover page (same surname), the President's words before the speaker ("the representative of Egypt"), or the President's own national statement. |
| `role` | `"member_state" \| "observer" \| "chair" \| "secretariat" \| "briefer"` |  |
| `national_capacity` | `boolean` | New. The President speaks for their own country. |
| `function` | `string \| null` |  |
| `on_behalf_of` | `string \| null` | The group the speaker may speak for (a guess, listed as issue `group_tag`). Information only: the statement counts for the speaker's country. |
| `on_behalf_of_source` | `"text" \| "index" \| null` | New. |
| `spoke_in` | `string \| null` | Language name: "Korean". |
| `spoke_in_note` | `string \| null` | New. "English text provided by the delegation". |

#### `StatedVote`

The vote a Council member states in its statement (positions.py).

| Field | Type | Description |
|---|---|---|
| `vote_event_id` | `string` | -> vote_events._id. One sentence can be about several votes. |
| `vote` | `"Y" \| "N" \| "A" \| "not_Y"` | not_Y = against or abstained. |
| `intended` | `boolean` | Future form, before the vote. |
| `ambiguous` | `boolean` | About one of several amendments, not clear which. |

#### `StatementDerived`

| Field | Type | Description |
|---|---|---|
| `links?` | `Link[]` |  |
| `links_at?` | `Date` |  |
| `stated_votes_at?` | `Date` | When sentences[].stated_votes was written. |
| `reason_run?` | `ReasonRun` |  |

### `resolutions`

#### `Resolution`

SC rows of Janic's `resolutions` collection, from catalogue voting data (B23).

| Field | Type | Description |
|---|---|---|
| `_id` | `string` | UNDL record id of the voting data. |
| `source_dataset` | `"SC"` |  |
| `resolution` | `string` |  |
| `title` | `string \| null` | SC dataset `description` (245 $a). Replaces the reserved SC field `description`. |
| `title_md5` | `string \| null` |  |
| `date` | `Date` |  |
| `session` | `null` |  |
| `session_label` | `null` |  |
| `modality` | `"Vote, recorded" \| "Vote, non-recorded" \| "Without a vote"` |  |
| `meeting` | `string \| null` |  |
| `draft` | `string \| null` |  |
| `committee_report` | `null` |  |
| `amended_draft` | `null` |  |
| `related_documents` | `null` |  |
| `agenda_title` | `string \| null` | SC dataset `agenda` (991 $c). Replaces the reserved SC field `agenda`. |
| `subjects` | `null` | Not filled until the 650 terms are checked. |
| `subject_strings` | `null` |  |
| `vote_note` | `string \| null` |  |
| `total_yes` | `number \| null` |  |
| `total_no` | `number \| null` |  |
| `total_abstentions` | `number \| null` |  |
| `total_non_voting` | `number \| null` |  |
| `total_ms` | `number \| null` | The totals of the vote event if there is one (they can differ from the catalogue's 996 when the record wins, see `vote_events.merge`); else the catalogue's 996. |
| `votes?` | `Record<ISO3, "Y" \| "N" \| "A" \| "X">` | Missing when a vote event holds the votes (D4). Present only when no record was parsed. |
| `vote_event_id` | `string \| null` | New. -> vote_events._id |
| `issues` | `Issue[]` | New. `no_vote_event`: the meeting record is not parsed (count.py). |
| `source_updated_at` | `Date` |  |
| `inserted_at?` | `Date` |  |

<!-- generated: end -->

## 2. Meeting record (paragraphs.py)

### `sc_meeting_pages`

```ts
type MeetingPages = {
  _id: string                  // symbol
  pages: string[]              // text of each PDF page, in order
  margin: {                    // the blocks in the header/footer zone, for sc.check
    dropped: number            // blocks dropped as running header, footer or page number
    kept: { page: number, y0: number, text: string }[]   // blocks in the zone kept as body text
  }
}
```

### `sc_meeting_paragraphs`

```ts
type Paragraph = {
  _id: string                  // "<symbol>#p<para>"
  symbol: string
  para: number                 // paragraph number in the record, from 1
  page: number                 // page where the paragraph starts
  style: "regular" | "bold" | "italic"   // bold = heading, italic = narration
  lead_bold: string | null     // the bold text the paragraph opens with (a speaker name). Null for 85%
  kind: "front matter" | "text" | "vote label" | "vote list"
  is_footnote: boolean
  boxes: number[][]            // [page, x0, y0, x1, y1]. Two boxes when the paragraph crosses a page
  text: string
}
```

## 3. Catalogue (catalog.py): caches of the MARC API

Names as in the Library's SC voting dataset and MARC (rule T1); `_id` is the record's `undl_id`.
`date` stays text as the source gives it; `updated` (the MARC record's `updated`) is a Date.
Each row of the three `sc_catalog_*` caches also has `council_year` (80 = 2025): the year of the
search that found it. A run of `catalog.py` for some years replaces only the rows of those years.

### `sc_catalog_drafts` (B02)

```ts
type CatalogDraft = {
  _id: string                  // undl_id
  draft: string                // "S/2025/112" (191$a)
  date: string                 // 269$a
  event_type: "draft" | "amendment"   // 245$a. 80 / 5
  amended_draft: string | null // for an amendment: the draft it changes
  description: string | null   // 239$a: "Draft resolution [on …]". Null for amendments
  sponsors: string[]           // 710$a, country names as the library writes them. Empty for 3
  meetings: string[]           // 993$a: linked "S/PV.…" symbols
  resolution: string | null    // 993$a: "S/RES/2774(2025)". Null if not adopted (14 rows)
  vetoed: boolean              // 089$a = "Veto". True for 8
  outcome_note: string | null  // 515$a: text for failed drafts and amendments
  agenda: string | null        // 991$c
  updated: Date | null
}
```

### `sc_catalog_votes` (B23)

```ts
type CatalogVote = {
  _id: string                  // undl_id
  resolution: string | null    // 791$a. Null for a failed draft
  draft: string                // 993$a. CAN DIFFER from the voted draft: match by _id or resolution
  meeting: string              // 952$a
  date: string                 // 992$a
  description: string | null   // 245$a: "Security Council resolution 2768 (2025) [on …]"
  agenda: string | null        // 991$c
  modality: "Vote" | "Veto"    // 590$a
  vote_note: string | null     // 996$a
  total_yes: number            // 996$b
  total_no: number             // 996$c
  total_abstentions: number    // 996$d
  total_non_voting: number     // 996$e
  total_ms: number             // 996$f. Always 15
  votes: { ms_code: ISO3, ms_name: string, ms_vote: "Y" | "N" | "A" | "X", permanent_member: boolean }[]   // 967
  updated: Date | null
}
```

### `sc_catalog_speeches` (B22)

```ts
type CatalogSpeech = {
  _id: string                  // undl_id of the speech-index entry
  meeting: string              // "S/PV.9830"
  date: string
  speaker: string              // "Abdelkhalek, Osama Mahmoud"
  affiliation: string          // "Egypt"
  on_behalf: string | null     // "Group of Arab States". Set for 213 of 8,653
  agendas: string[]            // "S/80 [50] PALESTINE QUESTION": the meeting's agenda items
}
```

### `sc_marc_records`

The full MARC record as the API returns it: `{ "<tag>": [ { indicators, subfields: [{ code, value }] } ] }`,
plus `_id` (the `undl_id`, as text), `created`, `updated`. `catalog.py` reads only the tags in
`SOURCES.md`. The subject terms in `650` are in the record, but nothing reads them yet.

## 4. Country names (countries.py)

### `sc_country_names`

| Field | Meaning |
|---|---|
| `_id` | name as printed in a record (heading, national statement, cover page, roll call) |
| `iso_code` | ISO3 code (as in `member_states`). Null for organisations and unknown names |
| `kind` | Janic's sponsor types: `state`, `observer` (observer States and organisations such as the EU), `un_body`, `group`, `unknown` |
| `method` | how the code was found: `reviewed`, `manual`, `member_states`, `catalogue`, `unmapped` |
| `reviewed` | `true` when a person checked the row (kept on every re-run) |
| `n_uses` | number of uses |
| `example` | a meeting where it appears |

## 5. Reason model (reason/)

### `sc_reason_sentences` (frozen; `sc_reason_versions` has the hash of each version)

Version 1 was frozen before the consolidation, so it keeps the old names and values (`role`
`speaker` / `national`, `statement_type` `before` / `after`, `event_ids` like `S/PV.9836#1`).
`reason/sentences.py` checks it on every run: the rows must still give the manifest's SHA-256, and
the sentences must equal `statements.sentences`. Later versions keep these field names (the labelling
and training code reads them), without `start`/`end`. Read a table with
`sentences.load_statements()`.

```ts
type Sentence = {
  _id: string                  // "v1/S/PV.9836#s10:0"
  version: number
  sentence_id: string          // "S/PV.9836#s10:0"
  statement_id: string
  k: number                    // sentence number in the statement = index in statements.sentences
  n_in_statement: number
  para: number
  start: number                // v1 only: character offsets in the old statement text
  end: number
  text: string                 // = statements.sentences[k].text
  n_words: number
  meeting: string
  date: string                 // "2025-11-17"
  year: number
  split: "train" | "dev" | "test"   // dev from 2025-11-01, test = year 81. 4,465 / 1,312 / 4,065
  role: string
  affiliation: string          // as printed
  ms_code: ISO3
  spoke_in: string | null
  collective: boolean
  on_behalf: string | null
  statement_type: "before" | "after"
  link_scope: string[]
  drafts: string[]             // drafts the statement is linked to
  event_ids: string[]
  provisional: boolean
  text_sha256: string          // = statements.text_sha256
  record_sha256: string
}
```

### `sc_reason_labels`

One document per sentence and label set (`label_set`: `human_check`, `human_check2`,
`claude_check`, `agent_<set>_<run>`). Fields: `sentence_id`, `statement_id`, `k`, `set`, `label`
(0 or 1: the sentence gives a reason), `key`, `statement_no_reason`, `statement_hard`, `note`,
`annotator`, `source` (`human` or `llm-subagent`), `guideline` (version), `sentences_version`,
`labelled_at`, `ls_task_id`, `ls_annotation_id`. Agent labels add `run`, `prompt_sha256` and `why`.
Access: `labelstudio.save_labels` /
`load_labels`.

### `sc_reason_runs`

One document per model run (`_id` = run): `config` (args, base model and commit, label sets and
their SHA-256, the table's SHA-256, versions), `metrics` (one row per epoch, dev) and
`dev_predictions` (best epoch, one row per dev sentence, no text). The scores of `predict` go into
the statements (`sentences[].reason_score`, `derived.reason_run`).

## 6. Things to know

- **A missing PDF gives a short meeting.** The 5 meetings without a PDF have `meeting_type: null`,
  no `members`, no PDF fields under `sources.ods`, `agenda_items: []` and `n_statements: 0`.
- **`provisional` does not separate good from bad records.** It is true for 513 of 516 meetings.
  Use `text_sha256` to see a correction. Do not show it to users.
- **`sc_catalog_votes.draft` can name another draft** than the one voted. Join by `_id` or
  `resolution`.
- **Ids that carry a symbol** (vote event and statement `_id`) contain `(Resumption1)` for resumed meetings.
- **The statement text is stored once, as `sentences`.** Join the sentences with a space to show
  the text; `para` tells where a paragraph starts. A new `text_sha256` or `splitter_version` replaces
  the statement, which clears `stated_votes`, `reason_score` and `derived`.
- **A resolution without a vote event keeps its own `votes`** (now one: S/RES/2839(2026), meeting
  S/PV.10280 not yet fetched). Decision D4 is open.
- **A communiqué is a private meeting.** `fetch.py` reads the type from page 1 of the PDF.
- **`vote_events.evidence` keeps what the record printed** (roll call, announced counts, the
  parser's vote type), also when `votes` comes from the catalogue. `sc.check` compares them.
