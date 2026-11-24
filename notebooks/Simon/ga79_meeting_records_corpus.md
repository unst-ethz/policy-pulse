# UN General Assembly, session 79: meeting records, speeches and resolutions

The meeting records of the 79th regular session of the UN General Assembly (September 2024 to September 2025), cut into paragraphs and speeches, plus the session's resolutions with what links them to those speeches. Built from public UN sources on 3 November 2026.

All files are JSON Lines (one JSON object per line). In pandas: `pd.read_json("speeches.jsonl", lines=True)`.

## Files

| File | Rows | One row per | Key |
|---|---|---|---|
| `speeches.jsonl` | 11,462 | speech (one speaker's turn) | `symbol` + `seq` |
| `resolutions.jsonl` | 343 | resolution | `symbol` |
| `meeting_paragraphs.jsonl` | 53,633 | paragraph of a meeting record | `symbol` + `para` |
| `meeting_records.jsonl` | 301 | meeting record, raw text per page | `symbol` |
| `undl_speech_index.jsonl` | 7,179 | library catalogue entry for a speech (no text) | `undl_id` |
| `resolution_to_meetings.ipynb` / `.py` | | walkthrough notebook (Jupyter / marimo) | |

`symbol` is the UN document symbol of the meeting record (`A/79/PV.47` = plenary meeting 47, `A/C.3/79/SR.12` = Third Committee meeting 12) or of the resolution (`A/RES/79/127`). Any document can be opened at `https://docs.un.org/<symbol>`, e.g. https://docs.un.org/A/79/PV.47.

## What the meeting records are

The General Assembly meets in plenary and in six Main Committees. Most of the work on a resolution happens in a committee, and the plenary then adopts the committee's drafts, often in a single meeting.

| Body | Records | Kind |
|---|---|---|
| Plenary | 97 | verbatim (`PV`) |
| First Committee (disarmament) | 12 `PV` + 1 `SR` | verbatim |
| Second to Sixth Committee | 191 | summary records (`SR`) |

**Summary records are not verbatim.** The Secretariat writes them in the third person ("Mr. Lippwe (Federated States of Micronesia) said that…"), shortened. Only the plenary and First Committee records hold what was actually said. Keep this in mind for any text analysis; the `form` column of `speeches.jsonl` says which kind a speech is.

## `speeches.jsonl`

| Column | Meaning |
|---|---|
| `symbol`, `seq` | meeting record and the speech's position in it (1, 2, …) |
| `body` | "Plenary" or the committee |
| `speaker` | as printed: "Mr. Oussein", "The Acting President", "President Ruto" |
| `affiliation` | the country or organisation in brackets after the name |
| `affiliation_extra` | further bracketed text, e.g. "on behalf of the Group of 77 and China" |
| `address_by` | for Heads of State/Government, the full title from the heading ("Mr. William Samoei Ruto") |
| `spoke_in` | language if not English ("French"); the text is the English interpretation |
| `role` | `speaker`, `presiding` (the President/Chair, 2,907 speeches) or `secretariat` |
| `form` | `verbatim` or `summary` (see above) |
| `agenda_item` | agenda item as printed in the heading: "85", "12 and 13", "90 to 106" |
| `agenda_numbers` | the same as a list of item numbers, ranges expanded: `["90", …, "106"]` |
| `agenda_title` | the item's title, where the record gives it |
| `text` | the speech, paragraphs separated by a blank line |
| `first_para`, `last_para` | the paragraphs (`para` in `meeting_paragraphs.jsonl`) it spans |
| `n_paragraphs`, `n_chars` | size |

Most analyses will want `role == "speaker"` only.

## `resolutions.jsonl`

| Column | Meaning |
|---|---|
| `symbol` | `A/RES/79/127` |
| `undl_id` | the record's ID in the UN library's catalogue API: `https://metadata.un.org/editor/api/marc/bibs/records/<undl_id>` |
| `date`, `title` | adoption date, title |
| `agenda` | agenda item(s) with sub-item letter and title: `[{"item": "71b", "title": "Human rights questions…"}]` |
| `agenda_numbers` | the item numbers without the letter (`["71"]`); this is what speeches carry |
| `meetings` | the plenary meeting that adopted it according to the catalogue (`["A/79/PV.47"]`); wrong for 7 resolutions, the meeting number in `adoption_note` is right for all |
| `drafts` | the draft it was adopted from: `A/C.6/79/L.15` = Sixth Committee draft, `A/79/L.94` = draft tabled directly in plenary; empty for 27 |
| `committee_reports` | the committee's report to the plenary, if it went through a committee |
| `adoption_note` | "Adopted without vote, 47th plenary meeting" or "Adopted 182-0-3, 43rd plenary meeting" (yes-no-abstentions) |

Resolutions with parts (A, B, …) appear twice: once as a whole (`A/RES/79/93 A-B`) and once per part (`A/RES/79/93[A]`, `A/RES/79/93[B]`). Drop one of the two for counts.

Country-by-country votes are not in this bundle; they come from the UN Digital Library's voting records.

## From a resolution to its meeting record

`resolution_to_meetings.ipynb` (Jupyter) and `resolution_to_meetings.py` (the same for marimo, with a dropdown) take one resolution and show the passages of the plenary meeting record where it was adopted: the adoption itself (introduction, recorded vote, explanations of vote around it) and every other paragraph of that record naming the resolution. The plenary record adds the number to each decision ("…was adopted (resolution 79/183)"), which is what the notebook looks for; it finds it for all 343 resolutions.

Beyond that the bundle has what you need to go further: the agenda item and draft symbol of every resolution, and the same agenda items on every speech, so committee debates can be connected too. No source says which speech is about which resolution, so any such link is yours to define.

To run it, from this folder: `uv run --with jupyter --with pandas jupyter lab`, or `uvx marimo edit --sandbox resolution_to_meetings.py`. Both read the JSONL files from the current directory.

## Known gaps and errors

- **Missing meetings.** Only records already published on the UN's document system (checked 28 October and 3 November 2026) are in. The plenary has meetings 1 to 96 except PV.76, plus two meetings resumed after a break, which are records of their own (`A/79/PV.55(Resumption1)`, `A/79/PV.56(Resumption1)`); any later meetings are not published yet. Every resolution's adopting meeting is in. The First Committee is the big gap: it has only 13 of at least 34 meetings (PV.14 to PV.33, its thematic debates and votes, are not yet published). For First Committee resolutions, Their committee debate is therefore only the general debate (tagged "90 to 106"), not the debate on the specific topic.
- **Parsing.** Speeches are cut out of the PDFs by their layout (a bold speaker name opens each). Compared with the UN library's own speech index (`undl_speech_index.jsonl`), per body:

  | Body | Recall | Precision |
  |---|---|---|
  | Plenary | 98.2% | 97.1% |
  | First Committee | 97.4% | 95.5% |
  | Second Committee | 98.4% | 97.1% |
  | Third Committee | 98.9% | 97.3% |
  | Fourth Committee | 98.9% | 97.4% |
  | Fifth Committee | 98.2% | 88.2% |
  | Sixth Committee | 97.7% | 95.8% |

  Recall = share of indexed speakers we found; precision = share of our speakers the index has. A speaker we have and the index doesn't is either a parsing error or someone the library didn't index; we haven't checked which. 0.8% of body text ended up in no speech (front matter, election results).
- **Agenda items:** 565 speeches have none. Sub-items ("71 (b)") are not captured on the speech side.
- **Names:** `speaker` is the name as printed, often only a surname, and the same person can appear in several spellings. The library index has full names.

## `meeting_paragraphs.jsonl` and `meeting_records.jsonl`

The layers below the speeches, for anyone who wants to redo the cutting. `meeting_paragraphs.jsonl` has every body paragraph with its page, `style` (`bold` heading, `italic` procedural narration, `regular`), `lead_bold` (the bold text it opens with, i.e. a speaker's name), `kind` (`text`, or `vote label`/`vote list` for recorded-vote country lists), `is_footnote`, and `boxes` (position in the PDF: page, x0, y0, x1, y1 in points). Page headers and footers are removed. `meeting_records.jsonl` is the raw text of every page, untouched.

## `undl_speech_index.jsonl`

The Dag Hammarskjöld Library's catalogue of speeches: one entry per speaker per meeting, `title` = "Surname, Given names (Country)". It holds no text. Presiding officers appear under their own name with the office in brackets.

## Sources and terms

- Document list and resolution metadata: UN Digital Library MARC API (`metadata.un.org`).
- PDFs: UN Official Document System (`documents.un.org`), English versions.
- Built with the notebook `notebooks/janic/session80_corpus.py` in the policy-pulse repository.

UN documents are public; reuse is subject to the UN's terms of use (https://www.un.org/en/about-us/terms-of-use). Cite the original documents by symbol.
