# Where each piece of information comes from

The SC pipeline combines two sources. Use structured data where it exists; read the PDF only for
what nothing else records.

| Source | Accessed by | Gives |
|---|---|---|
| **Catalogue**: UN library MARC API (`metadata.un.org/editor/api/marc/bibs`) | `fetch.py`, `catalog.py` | list of meetings; drafts and amendments with sponsors, links and outcome; country-by-country votes; who spoke at which meeting |
| **Record**: the meeting's verbatim record, English PDF from documents.un.org | `fetch.py` → `paragraphs.py` → `record.py` | order of the votes, roll calls the catalogue lacks, procedural motions, Council composition, which statements came before/after which vote, the statement text |
| **Derived** | `count.py` | ids, clusters, counts, merge status, checks |

**At a glance.** Which source fills the fields of each collection (details per field below):

| Collection | From the catalogue only | From the PDF only | From both |
|---|---|---|---|
| `meetings` | symbol, date, title | meeting type, Council members, agenda items, number of statements | — |
| `vote_events` | voting record id, title, agenda, sponsors, amended draft, vote note | order of the votes, draft symbol, place in the PDF, "statements before the voting" | `votes` (with totals and `vetoed_by`), `outcome`, `event_type`, `resolution`: see "Merge status" |
| `resolutions` | all other fields (one row per adopted resolution, B23) | — | totals: taken from the vote event, if one exists |
| `statements` | — | text, sentences, speaker, links to votes, stated votes | `on_behalf_of`: the speech index wins; else "on behalf of …" in the text (experimental) |
| `sc_country_names` | — | the printed names (headings, cover pages, roll calls) | the ISO3 code: reviewed rows → manual table → app `member_states` (Postgres) → catalogue |

A vote in the PDF is matched to the catalogue by its draft symbol at that meeting.

```mermaid
flowchart LR
    classDef cat fill:#e7f0fb,stroke:#3b6fb6
    classDef pdf fill:#fdf0e2,stroke:#c26a1f
    classDef run fill:#f1f1f1,stroke:#555
    classDef rev fill:#e3f3e8,stroke:#1f7a3a

    MARC[("Catalogue<br/>(MARC API)")]:::cat
    PDF[("Meeting record PDFs")]:::pdf
    MS[("member_states<br/>(app Postgres)")]

    MARC -->|"B03 meeting list"| fetch["fetch.py"]:::run
    fetch -->|"downloads"| PDF
    fetch --> meetings[("meetings")]
    MARC -->|"B02 drafts, B23 votes,<br/>B22 speech index"| catalog["catalog.py"]:::run
    PDF --> paragraphs["paragraphs.py<br/>record.py"]:::run
    paragraphs -->|"headings, cover pages,<br/>roll calls"| countries["countries.py"]:::run
    catalog -->|"B23 country names"| countries
    MS --> countries
    countries --> names[/"sc_country_names<br/>REVIEW"/]:::rev
    paragraphs -->|"composition, vote order,<br/>roll calls, results"| count["count.py<br/>(merge)"]:::run
    catalog -->|"drafts, votes"| count
    names --> count
    count --> events[("vote_events<br/>resolutions")]
    paragraphs --> statements["statements.py"]:::run
    catalog -->|"speech index<br/>(groups)"| statements
    names --> statements
    statements --> docs[("statements")]
    statements -->|"members, agenda_items,<br/>n_statements"| meetings
    events --> links["links.py"]:::run
    docs --> links
    links -->|"derived.links,<br/>sentences[].mentions"| docs
    links --> review1[/"links_review.csv<br/>REVIEW"/]:::rev
    links --> positions["positions.py"]:::run
    events --> positions
    positions -->|"sentences[].stated_votes"| docs
    positions --> review2[/"positions_review.md<br/>REVIEW"/]:::rev
    predict["reason/train.py predict"]:::run -->|"sentences[].reason_score"| docs
    meetings & events & docs & names --> check["sc.check"]:::run
    check --> review3[/"check_report.md<br/>REVIEW"/]:::rev
```

Blue: from the catalogue. Orange: read from the PDF. Grey: script. White: stored data. Green: a
person checks it.
Change the diagram when a step changes.

## What the catalogue has, and what it lacks

Checked on years 80–81 (Nov 2026):

| Catalogue record (field 089 $b) | Coverage | Missing |
|---|---|---|
| Meeting record `S/PV` (B03…) | every meeting | votes, speakers, order (only a one-line outcome note in 991 $e) |
| Draft / amendment `S/YYYY/N` (B02) | every draft and amendment put to a vote: 84 | procedural motions (e.g. the S/PV.9866 motion to adjourn) are not documents |
| Voting data (B23) | adopted resolutions, plus failed drafts as they are catalogued (e.g. S/2025/353, vetoed, as "Work in progress"): 72 | **amendments, procedural motions, most failed drafts** |
| Speech index (B22) | one entry per speaker per meeting: 8,401 | text, order, before/after the vote; the President is indexed in some meetings only. The attached PDF is the whole meeting record, not the speech |

So the record remains the only source for statement text and stated votes, and for the roll calls of
amendments, procedural motions and failed drafts.

## `meetings` (fetch.py, statements.py)

| Field | Source | Field / element |
|---|---|---|
| `sources.catalogue.undl_id`, `sources.catalogue.symbol`, `date`, `title` | catalogue (brief search) | `_id`, `symbol`, `date`, `title` |
| `_id`, `meeting_number`, `resumption` | derived | from the catalogue symbol (`S/PV.9908 (Resumption 1)` → `S/PV.9908(Resumption1)`) |
| `sources.ods.status`, `available`, `downloaded_at`, `checked_at`, `error` | derived | download step |
| `meeting_type`, `sources.ods.n_pages`, `provisional`, `text_sha256` | record | page 1 "communiqué" → `private`; page count; page 1 "Provisional"; hash of the text |
| `members`, `agenda_items`, `n_statements` | record (statements.py) | cover page names → ISO3 (`sc_country_names`); the headings; the statements |
| `issues` | derived (fetch.py) | `pdf_missing` (not on ODS yet), `pdf_error` (download failed) |
| `source_updated_at` | — | null: the brief search result has no `updated` |

## `sc_catalog_*` (catalog.py)

Caches: names as in the Library's dataset and MARC. `updated` = the record's MARC `updated` time.

**`sc_catalog_drafts`**, from the full MARC record of each draft/amendment:

| Column | MARC field |
|---|---|
| `_id` (undl_id), `draft` | `_id`, 191 $a |
| `date` | 269 $a |
| `event_type`, `amended_draft` | 245 $a ("Amendment to the draft resolution contained in document S/2025/112") |
| `description` | 239 $a |
| `sponsors` | 710 $a |
| `meetings`, `resolution` | 993 $a (linked documents: `S/PV.…`, `S/RES/…`) |
| `vetoed`, `outcome_note` | 089 $a = "Veto"; 515 $a |
| `agenda` | 991 $c |
| `updated` | `updated` |

**`sc_catalog_votes`**, from the full voting-data record:

| Column | MARC field |
|---|---|
| `_id` (undl_id), `resolution` | `_id`, 791 $a (empty for failed drafts) |
| `draft`, `meeting`, `date` | 993 $a, 952 $a, 992 $a |
| `description`, `agenda` | 245 $a, 991 $c (the SC dataset's `description` and `agenda`) |
| `modality`, `vote_note` | 590 $a ("Vote", "Veto"), 996 $a |
| `total_yes/no/abstentions/non_voting/ms` | 996 $b $c $d $e $f |
| `votes[]`: `ms_code`, `ms_name`, `ms_vote`, `permanent_member` | 967 $c, $e, $d, $b = "P" |
| `updated` | `updated` |

**`sc_catalog_speeches`**, from the brief search result (no full record needed):
`meeting` = `symbol`; `speaker`, `affiliation`, `on_behalf` split from `title`
("Rivière, Nicolas de (France)", "Surname, Given names (Kuwait) (Group of Arab States)").

## `vote_events` (count.py)

Matching: a record event is matched to the catalogue by **draft symbol at that meeting**
(`catalog_drafts.meetings` / `catalog_votes.meeting`).

| Field | Source | How |
|---|---|---|
| `_id`, `seq`, `cluster` | derived | order of the roll calls in the record |
| `meeting`, `date` | catalogue | `meetings` |
| `undl_id`, `source_updated_at` | catalogue | voting record id and its `updated`, as in the library's dataset; null without voting data |
| `event_type` | catalogue → record | `event_type` (draft/amendment) if the draft is catalogued, else the President's call to vote (`procedural`, `other`). Merge status |
| `draft` | record | symbol in the President's call to vote (or the "before them document S/…" paragraph) |
| `amended_draft`, `title`, `agenda_title` | catalogue | `catalog_drafts`: `amended_draft`, `description`, `agenda` |
| `derived.sponsors`, `derived.sponsors_from` | catalogue | `catalog_drafts.sponsors` as Janic's Sponsor rows (`country_code` null until the GA sponsor matching runs); the draft's `updated` |
| `resolution` | catalogue → record | 993 link, else the record's "adopted as resolution N (YYYY)". Merge status |
| `outcome` | record | President's result paragraph (adopted / failed / vetoed); compared with the catalogue's veto marker. Merge status |
| `modality` | derived | `Vote, recorded` when there are country votes, else `Without a vote` (the GA job's values) |
| `total_*`, `vetoed_by` | catalogue → record | counted from the votes (next table) |
| `vote_note` | catalogue | 996 $a, else the draft's 515 $a; else null (the pipeline writes no text of its own) |
| `votes`, `vote_source` | catalogue → record | next table; `vote_source` says which. Merge status |
| `merge` | derived | how each of the four fields above was filled (Merge status, below) |
| `position` | record | page and paragraph of the call to vote … announced result |
| `before_announced` | record | the President's "statements before the voting" |
| `evidence` | record | as parsed, before the merge: `record_event_type`, `announced` (the President's counts), `roll_call` (the printed names per list) |
| `issues` | derived | every failed check (below) |

`A → B` = taken from A where it exists, else from B. For the fields with a merge status, a rule can
also keep B (Merge status, below). The counts of statements around a vote are not stored;
`count_report.md` lists them.

**`votes`** (ISO3 → vote):

| | `vote_source = catalogue` (voting data, B23) | `vote_source = record` (the roll call) |
|---|---|---|
| key | 967 $c | printed name → ISO3 by `sc_country_names` (countries.py) |
| value | 967 $d | roll-call list it appears in (`In favour` Y, `Against` N, `Abstaining` A; on the cover page but in no list X) |

`vote_source = record` when the catalogue has no voting data, or when the record wins
(`merge.votes = record_wins`).

### Merge status (`vote_events.merge`)

Four fields can come from both sources: `votes` (with the totals and `vetoed_by`), `outcome`,
`event_type`, `resolution`. `merge.<field>` says how `count.py` filled each one. Null: neither
source gives a value.

| Status | Meaning | Issue on the event |
|---|---|---|
| `same` | Both sources give a value. The values agree. | — |
| `catalogue_only` | Only the catalogue gives a value. | — |
| `record_only` | Only the record gives a value. It fills the gap. | — |
| `record_wins` | The values differ. A rule keeps the record's value. | `<field>_differ(s)` |
| `catalogue_wins` | The values differ. A rule keeps the catalogue's value. | `<field>_differ(s)` |
| `unresolved` | The values differ. No rule decides. The catalogue's value stays until a person decides. | `<field>_differ(s)`; `sc.check` adds `merge_unresolved` (error) |

| Field | Rule when the values differ |
|---|---|
| `votes` | The source whose totals equal the result the President announced wins (`matches_announced`). Both or neither: `unresolved`. |
| `outcome` | Only the catalogue's veto marker is compared. The record wins (`president_announced`; `under_9_votes`: the catalogue also marks a veto when the draft had fewer than 9 votes in favour, S/2026/870). |
| `event_type` | The catalogue wins (`catalogue_title`: 245 $a). |
| `resolution` | No rule: `unresolved`. |

Issue detail: `kept=record|catalogue rule=… record=… catalogue=…`. `votes_differ` adds
`announced=…` and `countries=…` (the countries whose votes differ).

## `resolutions`, SC rows (count.py)

One row per catalogue voting record (B23) of an adopted resolution. `_id` = its `undl_id`; `title`,
`agenda_title` = its 245 $a, 991 $c; `draft` from the draft record of the resolution (the voting
record's own 993 link can be wrong); `vote_event_id` = the vote event with the same `undl_id`. The
votes stay in `vote_events`; only a resolution without a vote event (its record is missing) keeps
its own `votes`. The totals are the vote event's (the record can win, see Merge status), else
the catalogue's 996.

## Steps 2–5 (countries.py, statements.py, links.py, positions.py)

All from the record unless stated; the catalogue only helps with countries and group statements.

| Document / field | Source | How |
|---|---|---|
| `sc_country_names.iso_code` | reviewed rows → manual table → member_states → catalogue | see `countries.py`; names from the headings, national statements, cover pages and roll calls. A person reviews a row in the collection (`reviewed: true`); observers and organisations are in its `MANUAL` table; member_states is the app's Postgres table (exact name); the catalogue's voting data by longest prefix ("UNITED KINGDOM" ⊂ "United Kingdom of Great Britain and Northern Ireland") |
| `statements`: `sentences`, `speaker.name`, `speaker.label`, `spoke_in`, `agenda_item`, `position` | record | speaker turns cut by `record.statements`, sentences by `splitter.py` |
| `speaker.affiliation_as_printed` | record → record cover → President's announcement | heading "(France)"; else the cover page's representative with this surname (`affiliation_source = cover`); else the President's last words before the speaker, "I now give the floor to the representative / (Permanent) Observer of X" or "… Mr. Petr Pavel, President of the Czech Republic" with the speaker's surname and X not an organisation (`affiliation_source = floor`, issue `affiliation_from_floor`); misspelt member names corrected only when the cover agrees (issue `heading_misspelt`) |
| `speaker.affiliation`, `entity`, `role` | `sc_country_names` | ISO3 of the printed name; kind `state` → `member_state`, `observer` → `observer`; no country → `briefer`; the President → `chair`; a `floor` name that the table does not know → `briefer` |
| `speaker.on_behalf_of` | catalogue → record | the speech index's second bracket (only if the country speaks once in the meeting); else "on behalf of <group>" in the first 400 characters. `on_behalf_of_source` = `index` / `text`; issue `group_tag` |
| `derived.links` | record | before/after blocks of `record.attach_statements`; draft and resolution from `vote_events` |
| `sentences[].mentions` | record | draft and resolution symbols that the sentence names (links.py) |
| `sentences[].stated_votes` | record | rules in `positions.py` on the sentences |
| recorded vote (review only) | `vote_events.votes` | the merged votes (`vote_source`, Merge status) |

## Cross-checks (in `issues` and `count_report.md`)

An issue is `{code, detail}`; the code is the first word below.

| Check | Compares |
|---|---|
| `pdf_missing`, `pdf_error` | meetings: ODS has no English PDF yet; the download failed |
| `country_unmapped` | `sc_country_names`: a printed name that no source maps to ISO3 |
| `no_vote_event` | resolutions: a catalogue resolution whose meeting record is not parsed (it keeps its own `votes`) |
| `votes_differ`, `outcome_differs`, `event_type_differs`, `resolution_differs` | the record vs the catalogue for one field; the detail says which value was kept and by which rule (Merge status) |
| `totals_mismatch` | President's announced counts vs the vote rows |
| `unknown_vote_label`, `voter_count`, `voter_without_code` | a roll-call label not in `LABEL_VOTE`; not 15 voters; a voter without ISO3 (left out of `votes`) |
| `no_vote_call`, `no_result`, `no_outcome`, `several_symbols_in_call` | the record parser (`record._describe`) |
| `heading_misspelt`, `affiliation_unmapped`, `national_without_country`, `affiliation_from_floor`, `group_tag` | statements: a member name corrected from the cover; a printed country without ISO3; a national statement whose country the cover page does not give; a country taken from the President's announcement (info, for review); an `on_behalf_of` guess (info, for review) |
| `veto_without_permanent_no` | a vetoed text without a permanent member's `N` |
| `draft_not_in_catalogue` | a voted draft or amendment the catalogue doesn't know |
| report: catalogue-only drafts / voting records | catalogue items linked to a fetched meeting that the record never votes on |
| report: speech index vs speaker headings | Council members (not the President) who spoke per the record vs per the index. Found a real miss: "Mr. Bonnafont: (France)" in S/PV.10098 (stray colon). `sc.check` does this for all countries (see below) |
| `before_block_unannounced` | before-vote speakers without the President's "statements before the voting" |
| `positions_review.md` | stated vote vs recorded vote, every difference listed |

## `sc.check` (all collections, read-only)

`python -m sc.check` runs after the pipeline. It reads the `issues` above and adds its own codes.
Each code has a severity: `error` (the data is wrong or lost), `warn` (a person must look),
`info` (for review, usually correct). The list with the full meanings is `check.CODES`; the
severity of the job `issues` is `check.ISSUE_SEVERITY` (default `warn`; `pdf_missing` is `warn`,
because a record that is not yet published must be fetched later). Output:
`sc_check_findings` (one document per finding), `sc_check_runs` (counts per run) and
`data/sc_meeting_records/check_report.md` (by code, for reading) and `check_findings.csv`
(one row per finding, with the meeting and a link to its record).

| Area | Codes | Compares |
|---|---|---|
| Council members | `members_not_15`, `members_differ_from_year`, `year_membership_unclear` (warn) | the cover page's 15 members vs the members that vote in the catalogue that year |
| Meetings | `meeting_type_differs_from_cover`, `meeting_not_parsed`, `public_meeting_without_statements` (warn) | the stored type vs page 1 of the PDF (communiqué = private); every downloaded meeting is parsed; every public meeting has statements |
| Text coverage | `text_without_statement` (error), `short_text_without_statement` (info) | each body paragraph after the first statement belongs to a statement (no lost text) |
| Page margins | `running_header_kept` (error), `margin_text_kept` (warn), `margin_not_logged` (info) | the blocks that `paragraphs.py` dropped or kept in the header/footer zone (`sc_meeting_pages.margin`) |
| Catalogue | `catalogue_vote_without_event`, `catalogue_vote_meeting_not_parsed` (warn), `catalogue_draft_without_event`, `meeting_unknown` (warn), `meeting_number_gap` (warn) | every catalogue vote and adopted/vetoed draft has a vote event; every meeting that the catalogue names exists; no meeting number between the first and the last stored meeting is missing |
| Votes | `announced_differs_from_votes`, `roll_call_differs_from_votes` (warn), `roll_call_differs_from_record_votes`, `roll_call_name_unmapped`, `roll_call_name_twice`, `roll_call_voter_not_member`, `merge_unresolved` | `vote_events.votes` vs the record's roll call and announced counts (`vote_events.evidence`) |
| Resolutions | `resolution_totals_differ` (warn), `resolution_link_broken`, `resolution_on_two_events` | each resolution points to one vote event with the same totals |
| Speech index | `speech_index_speaker_missing` (warn), `speech_index_country_differs` (info), `speech_index_in_capacity` (info) | every country that the index lists has a statement; if a statement has the speaker's surname with another country, or with no country and an office in the index, the record is used |
| References | `statement_meeting_missing`, `vote_event_meeting_missing`, `statement_record_stale`, `link_event_missing`, `link_event_differs`, `stated_vote_without_link`, `stated_vote_non_member`, `stated_vote_differs` (warn), `reason_score_stale` | links, stated votes and reason scores point to an existing vote event of the same draft and meeting, and to the current text |
| Reason tables | `frozen_table_differs`, `label_sentence_missing` | the frozen sentence table vs the statements; each label points to a frozen sentence |
| Jobs | `job_stale` (error), `job_never_recorded` (info) | each job in `sc_job_runs` finished after the jobs it reads (`check.READS`) |

Severity is `error` unless the table says `warn` or `info`.

Add a finding that a person examined and accepted to `check.ACCEPTED` with a reason. It stays in
the report, but it does not change the exit code.
