# Where each piece of information comes from

The SC pipeline combines two sources. Use structured data where it exists; read the PDF only for
what nothing else records.

| Source | Accessed by | Gives |
|---|---|---|
| **Catalogue**: UN library MARC API (`metadata.un.org/editor/api/marc/bibs`) | `fetch.py`, `catalog.py` | list of meetings; drafts and amendments with sponsors, links and outcome; country-by-country votes; who spoke at which meeting |
| **Record**: the meeting's verbatim record, English PDF from documents.un.org | `fetch.py` → `paragraphs.py` → `record.py` | order of the votes, roll calls the catalogue lacks, procedural motions, Council composition, which statements came before/after which vote, the statement text |
| **Derived** | `count.py` | ids, clusters, counts, checks |

```mermaid
flowchart LR
    classDef cat fill:#e7f0fb,stroke:#3b6fb6
    classDef pdf fill:#fdf0e2,stroke:#c26a1f
    classDef run fill:#f1f1f1,stroke:#555
    classDef rev fill:#e3f3e8,stroke:#1f7a3a

    MARC[("Catalogue<br/>(MARC API)")]:::cat
    PDF[("Meeting record PDFs")]:::pdf

    MARC -->|"B03 meeting list"| fetch["fetch.py"]:::run
    fetch -->|"downloads"| PDF
    MARC -->|"B02 drafts, B23 votes,<br/>B22 speech index"| catalog["catalog.py"]:::run
    PDF --> paragraphs["paragraphs.py<br/>record.py"]:::run
    paragraphs -->|"headings, cover pages,<br/>roll calls"| countries["countries.py"]:::run
    countries --> names[/"sc_country_names<br/>REVIEW"/]:::rev
    paragraphs -->|"composition, statements,<br/>vote order, roll calls"| count["count.py"]:::run
    catalog -->|"drafts, votes"| count
    count --> events[("vote_events<br/>resolutions")]
    paragraphs --> statements["statements.py"]:::run
    catalog -->|"speech index<br/>(fallback)"| statements
    names --> statements
    statements --> docs[("statements<br/>meetings (record fields)")]
    events --> links["links.py"]:::run
    docs --> links
    links -->|"derived.links,<br/>sentences[].mentions"| docs
    links --> review1[/"links_review.csv<br/>REVIEW"/]:::rev
    links --> positions["positions.py"]:::run
    events --> positions
    positions -->|"sentences[].stated_votes"| docs
    positions --> review2[/"positions_review.md<br/>REVIEW"/]:::rev
    predict["reason/train.py predict"]:::run -->|"sentences[].reason_score"| docs
```

Blue: from the catalogue. Orange: read from the PDF. Grey: script. Green: a person checks this file.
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
| `event_type` | catalogue → record | `event_type` (draft/amendment) if the draft is catalogued, else the President's call to vote (`procedural`, `other`) |
| `draft` | record | symbol in the President's call to vote (or the "before them document S/…" paragraph) |
| `amended_draft`, `title`, `agenda_title` | catalogue | `catalog_drafts`: `amended_draft`, `description`, `agenda` |
| `derived.sponsors`, `derived.sponsors_from` | catalogue | `catalog_drafts.sponsors` as Janic's Sponsor rows (`country_code` null until the GA sponsor matching runs); the draft's `updated` |
| `resolution` | catalogue → record | 993 link; the record's "adopted as resolution N (YYYY)" must agree |
| `outcome` | record | President's result paragraph (adopted / failed / vetoed); checked against the catalogue's veto marker |
| `modality` | derived | `Vote, recorded` when there are country votes, else `Without a vote` (the GA job's values) |
| `total_*`, `vetoed_by` | catalogue → record | counted from the votes (next table) |
| `vote_note` | catalogue | 996 $a, else the draft's 515 $a; else null (the pipeline writes no text of its own) |
| `votes`, `vote_source` | catalogue → record | next table; `vote_source` says which |
| `position` | record | page and paragraph of the call to vote … announced result |
| `before_announced` | record | the President's "statements before the voting" |
| `issues` | derived | every failed check (below) |

`A → B` = taken from A where it exists, else from B. The counts of statements around a vote are not
stored; `count_report.md` lists them.

**`votes`** (ISO3 → vote):

| | Catalogue voting data exists (`vote_source = catalogue`) | Otherwise (`vote_source = record`) |
|---|---|---|
| key | 967 $c | printed name → ISO3, learnt from the catalogue's voting data of the same years (longest prefix: "UNITED KINGDOM" ⊂ "United Kingdom of Great Britain and Northern Ireland") |
| value | 967 $d | roll-call list it appears in (`In favour` Y, `Against` N, `Abstaining` A; on the cover page but in no list X) |

## `resolutions`, SC rows (count.py)

One row per catalogue voting record (B23) of an adopted resolution. `_id` = its `undl_id`; `title`,
`agenda_title` = its 245 $a, 991 $c; `draft` from the draft record of the resolution (the voting
record's own 993 link can be wrong); `vote_event_id` = the vote event with the same `undl_id`. The
votes stay in `vote_events`; only a resolution without a vote event (its record is missing) keeps
its own `votes`.

## Steps 2–5 (countries.py, statements.py, links.py, positions.py)

All from the record unless stated; the catalogue only helps with countries and group statements.

| Document / field | Source | How |
|---|---|---|
| `sc_country_names.iso_code` | reviewed CSV → manual table → member_states → catalogue | see `countries.py`; names from the headings, national statements, cover pages and roll calls; observers and organisations in its `MANUAL` table |
| `statements`: `sentences`, `speaker.name`, `speaker.label`, `spoke_in`, `agenda_item`, `position` | record | speaker turns cut by `record.statements`, sentences by `splitter.py` |
| `speaker.affiliation_as_printed` | record → record cover | heading "(France)"; else the cover page's representative with this surname (`affiliation_source = cover`); misspelt member names corrected only when the cover agrees (issue `heading_misspelt`) |
| `speaker.affiliation`, `entity`, `role` | `sc_country_names` | ISO3 of the printed name; kind `state` → `member_state`, `observer` → `observer`; no country → `briefer`; the President → `chair` |
| `speaker.on_behalf_of` | record → catalogue | "on behalf of <group>" in the first 400 characters; else the speech index's second bracket (only if the country speaks once in the meeting) |
| `derived.links` | record | before/after blocks of `record.attach_statements`; draft and resolution from `vote_events` |
| `sentences[].stated_votes` | record | rules in `positions.py` on the sentences |
| recorded vote (review only) | `vote_events.votes` | catalogue voting data, else the record's roll call |

## Cross-checks (in `issues` and `count_report.md`)

An issue is `{code, detail}`; the code is the first word below.

| Check | Compares |
|---|---|
| `record_roll_call_differs_from_catalogue` | record roll call vs catalogue votes, country by country |
| `totals_mismatch` | President's announced counts vs the vote rows |
| `resolution_differs` | resolution number announced vs catalogue link (detail: `record=… catalogue=…`) |
| `unknown_vote_label`, `voter_count`, `voter_without_code` | a roll-call label not in `LABEL_VOTE`; not 15 voters; a voter without ISO3 (left out of `votes`) |
| `no_vote_call`, `no_result`, `no_outcome`, `several_symbols_in_call` | the record parser (`record._describe`) |
| `heading_misspelt`, `affiliation_unmapped`, `national_without_country` | statements: a member name corrected from the cover; a printed country without ISO3; a national statement whose country the cover page does not give |
| `veto_disagrees_with_catalogue`, `veto_without_permanent_no` | record outcome vs catalogue veto marker / permanent members' votes |
| `draft_not_in_catalogue` | a voted draft or amendment the catalogue doesn't know |
| report: catalogue-only drafts / voting records | catalogue items linked to a fetched meeting that the record never votes on |
| report: speech index vs speaker headings | Council members (not the President) who spoke per the record vs per the index. Found a real miss: "Mr. Bonnafont: (France)" in S/PV.10098 (stray colon) |
| `before_block_unannounced` | before-vote speakers without the President's "statements before the voting" |
| `catalogue_veto_but_under_9_votes` | catalogue marks a veto, but the draft had fewer than 9 votes and failed anyway (the record's outcome stands; PECULIARITIES 1.7) |
| `positions_review.md` | stated vote vs recorded vote, every difference listed |
