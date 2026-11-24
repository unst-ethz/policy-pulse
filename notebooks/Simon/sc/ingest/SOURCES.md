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
    paragraphs -->|"composition, statements,<br/>vote order, roll calls"| count["count.py"]:::run
    catalog -->|"drafts, votes"| count
    count --> events[("vote_events<br/>event_votes")]
    paragraphs --> statements["statements.py"]:::run
    catalog -->|"speech index<br/>(fallback)"| statements
    statements --> countries["countries.py"]:::run
    countries --> names[/"country_names.csv<br/>REVIEW"/]:::rev
    events --> links["links.py"]:::run
    statements --> links
    names --> links
    links --> review1[/"links_review.csv<br/>REVIEW"/]:::rev
    links --> positions["positions.py"]:::run
    events --> positions
    positions --> review2[/"positions_review.md<br/>REVIEW"/]:::rev
    positions -.->|"step 6, not built"| reasons["reason/*"]:::run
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

So the record remains the only source for statement text and position, and for the roll calls of
amendments, procedural motions and failed drafts.

## `meetings.jsonl` (fetch.py)

| Column | Source | Field / element |
|---|---|---|
| `undl_id`, `symbol_marc`, `date`, `title`, `agendas` | catalogue (brief search) | `_id`, `symbol`, `date`, `title`, `agendas` |
| `symbol`, `year`, `meeting_number`, `resumption` | derived | from the catalogue symbol (`S/PV.9908 (Resumption 1)` → `S/PV.9908(Resumption1)`) / search year |
| `source_url`, `pdf_path`, `status`, `downloaded_at`, `checked_at` | derived | download step |
| `n_pages`, `record_type`, `provisional`, `text_sha256` | record | page count; page 1 "communiqué" / "Provisional"; hash of the text |

## `catalog_*.jsonl` (catalog.py)

**`catalog_drafts.jsonl`**, from the full MARC record of each draft/amendment:

| Column | MARC field |
|---|---|
| `undl_id`, `draft` | `_id`, 191 $a |
| `date` | 269 $a |
| `kind`, `amends` | 245 $a ("Amendment to the draft resolution contained in document S/2025/112") |
| `description` | 239 $a |
| `sponsors` | 710 $a |
| `meetings`, `resolution` | 993 $a (linked documents: `S/PV.…`, `S/RES/…`) |
| `vetoed`, `outcome_note` | 089 $a = "Veto"; 515 $a |
| `agenda` | 991 $c |

**`catalog_votes.jsonl`**, from the full voting-data record:

| Column | MARC field |
|---|---|
| `undl_id`, `resolution` | `_id`, 791 $a (empty for failed drafts) |
| `draft`, `meeting`, `date` | 993 $a, 952 $a, 992 $a |
| `modality`, `vote_note` | 590 $a ("Vote", "Veto"), 996 $a |
| `total_yes/no/abstentions/non_voting/ms` | 996 $b $c $d $e $f |
| `votes[]`: `ms_code`, `ms_name`, `ms_vote`, `permanent` | 967 $c, $e, $d, $b = "P" |

**`catalog_speeches.jsonl`**, from the brief search result (no full record needed):
`meeting` = `symbol`; `speaker`, `affiliation`, `on_behalf` split from `title`
("Rivière, Nicolas de (France)", "Surname, Given names (Kuwait) (Group of Arab States)").

## `vote_events.jsonl` (count.py)

Matching: a record event is matched to the catalogue by **draft symbol at that meeting**
(`catalog_drafts.meetings` / `catalog_votes.meeting`).

| Column | Source | How |
|---|---|---|
| `event_id`, `event_seq`, `cluster`, `cluster_size` | derived | order of the roll calls in the record |
| `meeting`, `date`, `year` | catalogue | `meetings.jsonl` |
| `undl_id` | catalogue | voting record id, as in the library's dataset; empty without voting data |
| `event_type` | catalogue → record | `kind` (draft/amendment) if the draft is catalogued, else the President's call to vote (`procedural`, `other`) |
| `draft` | record | symbol in the President's call to vote (or the "before them document S/…" paragraph) |
| `amends`, `description`, `agenda`, `sponsors` | catalogue | `catalog_drafts` |
| `resolution` | catalogue → record | 993 link; the record's "adopted as resolution N (YYYY)" must agree |
| `outcome` | record | President's result paragraph (adopted / failed / vetoed); checked against the catalogue's veto marker |
| `modality`, `total_*`, `vetoed_by` | catalogue → record | counted from the vote rows (next table) |
| `vote_note` | catalogue → derived | 996 $a, else 515 $a, else "Adopted unanimously" |
| `vote_source` | derived | `catalogue` or `record`: where the votes came from |
| `first_para`, `last_para` | record | call to vote … announced result |
| `n_statements_before/after`, `n_nonmember_statements`, `n_president_national`, `before_announced`, `speakers_before/after`, `n_sentences_after` | record | speaker turns in the before/after blocks; member = on the cover page's list |
| `parse_flags` | derived | every failed check (below) |

`A → B` = taken from A where it exists, else from B.

## `event_votes.jsonl` (count.py)

| Column | Catalogue voting data exists (`source = catalogue`) | Otherwise (`source = record`) |
|---|---|---|
| `ms_code` | 967 $c | printed name → ISO3, learnt from the catalogue's voting data of the same years (longest prefix: "UNITED KINGDOM" ⊂ "United Kingdom of Great Britain and Northern Ireland") |
| `ms_name` | 967 $e (library style, upper case) | as printed in the roll call |
| `ms_vote` | 967 $d | roll-call list it appears in (`In favour` Y, `Against` N, `Abstaining` A; on the cover page but in no list X) |
| `permanent_member` | 967 $b | ISO3 in the catalogue's permanent-member set |

## Steps 2–5 (statements.py, countries.py, links.py, positions.py)

All from the record unless stated; the catalogue only helps with countries and group statements.

| Table / column | Source | How |
|---|---|---|
| `statements`: speaker, text, paragraphs, `spoke_in`, `agenda` | record | speaker turns cut by `record.statements` |
| `statements.affiliation` | record → record cover | heading "(France)"; else the cover page's representative with this surname (`affiliation_source = cover`); misspelt member names corrected only when the cover agrees |
| `statements.member` | record cover | affiliation is on the cover's list of members |
| `statements.collective`, `on_behalf` | record → catalogue | "on behalf of <group>" in the first 400 characters; else the speech index's second bracket (only if the country speaks once in the meeting) |
| `country_names.ms_code` | reviewed CSV → manual table → member_states → catalogue | see `countries.py`; observers and organisations in its `MANUAL` table |
| `statement_links`: block, scope, cluster | record | before/after blocks of `record.attach_statements` |
| `statement_links`: `event_type`, `draft`, `resolution` | `vote_events` | i.e. catalogue → record, as above |
| `statement_positions.stated_position`, `cue` | record | rules in `positions.py` on the statement text |
| `statement_positions.recorded_vote` | `event_votes` | catalogue voting data, else the record's roll call |

## Cross-checks (in `parse_flags` and `count_report.md`)

| Check | Compares |
|---|---|
| `record_roll_call_differs_from_catalogue` | record roll call vs catalogue votes, country by country |
| `totals_mismatch` | President's announced counts vs the vote rows |
| `resolution record=… catalogue=…` | resolution number announced vs catalogue link |
| `veto_disagrees_with_catalogue`, `veto_without_permanent_no` | record outcome vs catalogue veto marker / permanent members' votes |
| `draft_not_in_catalogue` | a voted draft or amendment the catalogue doesn't know |
| report: catalogue-only drafts / voting records | catalogue items linked to a fetched meeting that the record never votes on |
| report: speech index vs speaker headings | Council members (not the President) who spoke per the record vs per the index. Found a real miss: "Mr. Bonnafont: (France)" in S/PV.10098 (stray colon) |
| `before_block_unannounced` | before-vote speakers without the President's "statements before the voting" |
| `catalogue_veto_but_under_9_votes` | catalogue marks a veto, but the draft had fewer than 9 votes and failed anyway (the record's outcome stands; PECULIARITIES 1.7) |
| `positions_review.md` | stated position vs recorded vote, every difference listed |
