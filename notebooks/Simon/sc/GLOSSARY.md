# Glossary

The terms used in `README.md`, `RULES.md`, `SOURCES.md`, `PECULIARITIES.md`, the scripts and
`../vote_rationale_decisions.md`. Short meaning first; "Where" names the file or column.

## Steps at a glance

| Step | Script | Aim | Kind of work |
|---|---|---|---|
| 0 Fetch | `fetch.py`, `catalog.py` | Get every SC meeting record (PDF) of 2025–26, and the catalogue's structured data about them | download; reshape catalogue records into tables |
| 1 Count | `paragraphs.py`, `record.py`, `count.py` | Find every vote in the records, its votes per country and how many statements came before and after it. Answers: is there enough material? | read text from PDFs; join with the catalogue; checks |
| 2 Parse | `statements.py` | Cut every record into statements: who spoke, for which country, in which language, alone or for a group | read text; one join (speech index) |
| 4 Countries | `countries.py` | Turn every country name as printed into one ISO3 code, in a table a person checks | lookup table |
| 3 Link | `links.py` | Attach each statement to the vote it explains: before or after which vote | join on the order of the record |
| 5 Position | `positions.py` | Find what vote a delegation says it cast ("we abstained") and compare it with the vote it really cast | rules on text; join with the votes |
| 6 Reasons | (not built) | Find the sentences that give the reason for the vote | people label, then a model classifies |

Step 4 runs before step 3 because links carry country codes.

## UN and Council terms

| Term | Meaning | Where |
|---|---|---|
| SC | Security Council: 15 members, 5 permanent (CHN, FRA, GBR, RUS, USA) and 10 elected for two years | everywhere |
| GA | General Assembly: all 193 member states. The second track of the plan | plan |
| Year 80, 81 | The UN numbers its years from 1946. SC year 80 = 2025, 81 = 2026. GA "session 80" is a different thing (Sept 2025 – Sept 2026) | not stored: from `date` |
| Meeting | One formal SC meeting, numbered (9866, 9908 …). A long one can continue as a "resumption" | `meeting`, `meeting_number` |
| Resumption | Continuation of a meeting on another day, own record: `S/PV.9908 (Resumption 1)` | `resumption` |
| Private meeting / communiqué | Closed meeting; the record is a short communiqué with no speeches | `meeting_type = private` |
| President | The member who chairs the Council that month (rotates alphabetically). Calls the votes and announces results | `speaker.role = chair` |
| National statement | The President speaking for their own country: "in my capacity as the representative of …" | `speaker.national_capacity` |
| Council member | One of the 15 states on the Council that year. Only members vote | `meetings.members`; a speaker is a member if `speaker.affiliation` is in it |
| Non-member speaker | A state or organisation invited to speak (rule 37/39). It cannot vote | `speaker.affiliation` not in `meetings.members` |
| Composition | The 15 members of a meeting, read from the record's cover page | `record.composition` |
| Representative | The person who sits for a member, named on the cover page | cover lookup |
| Draft resolution | A text put to the vote, symbol `S/YYYY/N` | `draft` |
| Amendment | A proposed change to a draft, voted on before the draft; own symbol | `event_type = amendment` |
| Procedural vote | A vote on how the Council works (adopt the agenda, adjourn), not on a text. 9 votes are enough; no veto | `event_type = procedural` |
| Resolution | An adopted draft, symbol `S/RES/2774(2025)` | `resolution` |
| Adopted / failed / vetoed | Adopted: ≥9 yes and no permanent member against. Failed: under 9 yes. Vetoed: ≥9 yes but a permanent member against. Read from the President's fixed words, see `RULES.md` 3.2 | `outcome` |
| Veto | A permanent member's no vote on a non-procedural text | `vetoed_by` |
| Y / N / A / X | Yes, no, abstained, did not vote | `ms_vote` |
| Roll call | The printed list of who voted how: "In favour: … Against: … Abstaining: …" | `vote label`, `vote list` |
| Unanimous | All 15 voted yes. The record still prints the roll call | `vote_note` |
| Explanation of vote | A member says why it voted as it did, before or after the vote. The material this project is about | before/after blocks |
| Before / after the voting | The President gives the floor to members who want to speak before the vote, and after it | `timing` on a link: `before_vote` / `after_vote` |
| Group statement | One member speaks for several: "on behalf of the A3+" (the three African members, plus a Caribbean member when there is one), "the E10" (the ten elected members) | `speaker.on_behalf_of` |
| Spoke in | The speaker used another UN language; the record prints the interpretation: "spoke in French" | `spoke_in` |
| Agenda item | The topic under discussion ("The situation in the Middle East") | `agenda` |
| Observer | Present but not a member state: State of Palestine, Holy See | `kind = observer` |

## Documents and sources

| Term | Meaning | Where |
|---|---|---|
| Symbol | The UN's document id: `S/PV.9866` (meeting record), `S/2025/112` (draft), `S/RES/2774(2025)` (resolution) | meeting `_id`, `draft`, `resolution` |
| `S/PV` | "Procès-verbal": the verbatim record of an SC meeting | `meetings` |
| Record / meeting record | The verbatim record, the English PDF. Our source for text, order and before/after | `paragraphs.py`, `record.py` |
| Provisional | First issue of a record, about 2 weeks after the meeting. It can still be corrected; the final issue replaces it | `provisional` |
| documents.un.org (ODS) | The UN's document server. We download the PDFs from it | `fetch.py` |
| Catalogue | The UN library's catalogue (UN Digital Library), read through its MARC API. Our source for structured data | `catalog.py` |
| MARC | The library standard for catalogue records: numbered fields (191, 710 …) with lettered subfields ($a, $b …) | `SOURCES.md` |
| Field / subfield, `967 $d` | One MARC field and one of its parts, e.g. 967 $d = a country's vote | `SOURCES.md` |
| Record type B02, B03, B22, B23 | Catalogue record kinds (field 089 $b): B02 draft or amendment, B03 meeting record, B22 speech index, B23 voting data | `catalog.py` |
| Brief record / full record | The search returns a short version; the full one (all fields) needs a second call | `sc_marc_records` cache |
| Voting data | The catalogue's country-by-country votes for one resolution (B23). Missing for amendments, procedural votes and most failed drafts | `sc_catalog_votes` |
| Speech index | The catalogue's list of who spoke at which meeting (B22). No text, no order | `sc_catalog_speeches` |
| Library dataset | The library's SC voting CSV; our vote tables use its column names | `notebooks/data/SC/` |
| GA 79 corpus | The earlier GA meeting-records corpus. Our file layout copies it | `../ga79_meeting_records_corpus.md` |
| transcripts.un.org | Unofficial speech-to-text transcripts. Only a stopgap in the plan; not used | plan |
| `member_states` | The app's Postgres table of countries and their names; used to map names to ISO3 | `countries.py` |
| ISO3 | Three-letter country code: FRA, GBR, RUS | `speaker.affiliation`, keys of `votes`, `iso_code` in `sc_country_names` |

## Pipeline terms (how a record is read)

| Term | Meaning | Where |
|---|---|---|
| Paragraph | One paragraph of the PDF text, with page, position and font style | `sc_meeting_paragraphs` |
| Span, flags | A run of text with one font in the PDF. Flag 16 = bold, 2 = italic | `paragraphs.py` |
| Lead bold | The bold speaker name a paragraph opens with: "Mr. Nebenzia (Russian Federation):" | `lead_bold` |
| Heading | That opening line of a turn: speaker plus country in brackets | `affiliation_source = heading` |
| Front matter | The cover page: date, President, members and their representatives | `kind` |
| Turn | Everything one speaker says until the next speaker | `record.turns` |
| Statement | One turn, a run of the President's remarks, or a national statement. One document in `statements` | `_id` = `<meeting>#s<seq>` |
| Affiliation | The country or organisation a speaker speaks for, as printed | `affiliation` |
| Vote event | One vote in a meeting: call to vote → roll call → result | `vote_events`, `_id` = `<meeting>#v<seq>` |
| Call to vote | The President's "I shall put to the vote the draft resolution contained in document S/…" | `first_para` |
| Result paragraph | The President's "The draft resolution has received 13 votes in favour … has been adopted as resolution …" | `last_para`, `outcome` |
| Anchor | We find vote events from the printed roll calls first, then look around them for the call and the result | `record.vote_events` |
| Cluster | Votes with no Council speaker between them (e.g. three amendments then the draft). Statements before or after a cluster belong to all its votes | `cluster` |
| Before block / after block | The statements between the "before the voting" announcement and the first vote / after the last vote until the President moves on | `record.attach_statements` |
| State machine | The loop that walks the record and tracks "before / in vote / after / outside" to fill the blocks | `record.attach_statements` |
| Link | One statement attached to one vote event, with its timing and scope | `statements.derived.links` |
| Link scope | `single` (cluster of one vote), `cluster` (the block covers several votes); the kind of vote is in the vote event | `scope` |
| Timing | Before or after the vote: `before_vote` / `after_vote` (UN words: explanation of vote before / after the vote) | `timing` |
| Mentions | The draft and resolution symbols a sentence names. "The statement names its vote" is computed from them on read | `sentences[].mentions` |
| Stated vote | The vote a delegation says it cast, found by rules: "we abstained" → A. Not "position": a position is a place in the record (page, paragraph) | `sentences[].stated_votes` |
| `not_Y` | The text says "we could not support it": no or abstain, not clear which | `stated_votes[].vote` |
| Cue | The sentence the stated vote comes from | the sentence that holds `stated_votes` |
| Intended | Future form before the vote: "we will abstain" | `intended` |
| Consistency | Stated vote vs recorded vote: `consistent`, `differs`, `no_position_stated`, `ambiguous`, `not_comparable`. Computed on read, not stored | `positions_review.md` |
| Ambiguous | A sentence about one amendment ("the third amendment") in a cluster of several: we can't tell which, so it is not compared | `consistency` |
| Recorded vote | The vote in the roll call / voting data | `recorded_vote` |
| Vote source | Where the country votes came from: `catalogue` or `record` | `vote_source` |
| Issues | A list of failed checks for one document (`code`, `detail`); each one must be explained | `issues` |
| Fixed words | The set wording the President uses ("I shall put the draft resolution to the vote", "statements after the voting"). The rules key on them | `RULES.md` |
| Clean text | The PDF text with soft hyphens and invisible characters removed, done once when it is read | `paragraphs.clean` |
| `phrase()` | A one-line way to write fixed words with their small variants (optional "the", singular/plural) | `record.phrase` |
| Near miss | A President's remark that has the loose words of a rule but does not match it: a possible new variant | `count_report.md` |
| Reconciled | Record and catalogue give the same votes for every country, or every difference is explained | `count_report.md` |
| Pool | Sentences in member statements after a vote: the material for reason labelling | `n_sentences_after` |
| Scope (draft votes) | What the app shows and the plan evaluates: votes on draft resolutions. Amendment and procedural votes are parsed but only as scaffolding | `draft_vote`, reports |
| Scaffolding | Data we parse only so that the data in scope comes out right, e.g. amendment votes that keep their roll calls and sentences off the draft | plan |
| Review | What a person checks: `sc_country_names` (in MongoDB), `links_review.csv`, `positions_review.md` (files) | MongoDB, data folder |
| Manifest | The record of a frozen sentence table: hash, counts, rules | `sc_reason_versions` |
| Provenance | Where a row came from and when: url, download date, text hash | `source_url`, `text_sha256` |
| Hash (`sha256`) | A fingerprint of a text. It changes when a record is corrected, so old quotes can be found | `text_sha256`, `record_sha256` |
| Idempotent | Running a script again gives the same result and downloads nothing new | `fetch.py` |
| Collection | A MongoDB table of documents. The documents are `meetings`, `vote_events`, `statements`, `resolutions`; the SC pipeline data has the prefix `sc_` | `db.py` |
| Key | The column(s) that identify a row: `_id` of each collection (see FIELD_DICTIONARY.md) | `README.md` |

## Model and evaluation terms (plan, step 6)

| Term | Meaning |
|---|---|
| Reason sentence | A sentence that explicitly gives a reason for the delegation's own vote on the linked draft |
| Binary classifier | A model that answers yes/no for one sentence: is this a reason? |
| Pilot | Two people label ~50 statements to see if they agree on what a reason is |
| Annotator | A person who labels sentences |
| Agreement | How often two annotators give the same label (e.g. Cohen's kappa) |
| Test / dev / train set | Labelled data to measure the final model / tune it / train it. Split by meeting and by time so nothing leaks |
| Leak | Test data that resembles training data too closely (same meeting, same phrasing), so scores look better than they are |
| Rules baseline | A first classifier made of hand-written patterns, to beat |
| Pre-label | An LLM labels training data once; people correct it |
| Fine-tune | Train a small existing model (DeBERTa, ModernBERT, MiniLM) on our labels |
| Precision | Of the sentences we publish as reasons, the share that really are reasons |
| Lower 95 % confidence bound | The precision we can promise with 95 % certainty given the test set size; must be ≥95 % |
| Calibration (temperature scaling) | Adjust model scores so that "0.9" means right about 90 % of the time |
| Threshold | The score above which a sentence is published |
| Coverage | Per vote: statement found / none found / record not yet available |
| `ingestion_runs` | The app's table; a new successful row makes the app reload its data |
