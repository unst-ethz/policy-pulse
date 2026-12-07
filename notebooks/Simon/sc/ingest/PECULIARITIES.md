# Peculiarities of the SC sources

Everything odd we ran into while building steps 0–5 on the Council's years 80–81 (2025–26): in the
UN library catalogue, the documents.un.org downloads, the PDF layout, and the Council's own
conventions. Each entry gives an example, what the code does about it and where. Numbers are from
the full run (Nov 2026: 521 catalogued records, 502 downloaded) unless marked otherwise.

When something new turns up, add it here and point to the code that handles it.

## 1. Catalogue (UN library MARC API)

| # | Peculiarity | Example | Handling | Where |
|---|---|---|---|---|
| 1.1 | The search only returns brief records; other `format` values fail (400) or return URLs only. | `format=json` → a list of record URLs | Full records fetched one by one and cached | `catalog.full_record` |
| 1.2 | The year field `191__c` / `791__c` is shared with the General Assembly: `80` also matches GA session 80. | `089__b:B02 AND 191__c:80` → 548 hits, 53 of them SC | Always add `191__b:S/` (or `791__b:S/`) | `catalog.main`, `fetch.list_records` |
| 1.3 | Symbols contain spaces the document system doesn't use. | `S/PV.9908 (Resumption 1)`, `S/RES/2774 (2025)` | Normalised to `S/PV.9908(Resumption1)`, `S/RES/2774(2025)` | `common.ods_symbol`, `catalog.clean` |
| 1.4 | Record types are only told apart by field 089 $b. | B01 resolution, B02 draft/amendment, B03 meeting record, B06 veto, B22 speech, B23 voting data | Searches by type code | `catalog.main` |
| 1.5 | **Voting data covers adopted resolutions and some failed drafts only.** No amendments, no procedural votes. Failed drafts are added later as "Work in progress", with an empty resolution symbol. | S/2025/353 (vetoed): voting record titled "Work in progress – Draft resolution …"; the five S/PV.9866 amendments: none | Roll call taken from the record where the catalogue has none (`vote_source = record`: 20 of 90 events) | `count.merge_event` |
| 1.6 | **The voting data's link to its draft (993) is sometimes wrong.** | Resolution 2783 → S/2025/435 (the ICJ-election draft behind resolution 2784); resolution 2829 → S/2026/732 (a Secretary-General letter) | Voting data matched through the resolution: draft record → its resolution → voting data. Draft field used only for failed drafts | `count.main` (`draft_of`) |
| 1.7 | **The veto marker is set whenever a permanent member voted no**, also when the draft had fewer than 9 votes in favour and failed anyway. That isn't a veto (Charter Art. 27(3)). | S/2026/870: 3-1-11, United States against; catalogue says "Veto", the President says "failed to obtain the required number of votes" | The record's outcome stands; flag `catalogue_veto_but_under_9_votes` | `count.merge_event` |
| 1.8 | The speech index has one entry per speaker per meeting: no text, no order, no before/after the vote. | 12 entries for S/PV.9866 | Used only as a cross-check of who spoke | `count.main` |
| 1.9 | The President is indexed in some meetings and not in others (as "… (China) (UN. Security Council. President)"). | | President's country left out of the cross-check | `count.main` |
| 1.10 | Speech-index titles carry up to two bracket groups, nested brackets, offices and non-country affiliations. | `Surname, Given names (Kuwait) (Group of Arab States)`; `… (Iran (Islamic Republic of))`; `Pakistan. Deputy Prime Minister`; `UN. Special Envoy …`; `(personal capacity)` | Top-level bracket split → `affiliation`, `on_behalf`; `country_key` drops ". office"; UN officials not compared | `catalog.brackets`, `countries.country_key` |
| 1.11 | Group statements are filed under the group, not the speaking country. | Kuwait speaking for the Arab Group → `on_behalf = Group of Arab States` | Second source for `speaker.on_behalf_of` | `statements.main` |
| 1.12 | **The speech index lags and has gaps.** | 12 downloaded verbatim records have no index entries at all (e.g. S/PV.10171, 10201, 10249). In S/PV.10084 the A3+ members who spoke after Somalia's joint statement are missing | Unindexed meetings are not compared; remaining differences listed in `count_report.md` for review (12) | `count.main` |
| 1.13 | The file attached to a speech-index entry is the whole meeting record, not the speech, and can be a different version from documents.un.org's. The file URL returns JSON metadata; the bytes need `?action=download`. | S/PV.9866: 14 pages there, 13 from documents.un.org | Not used; the plan's provenance rule is to quote only from the copy whose hash is stored | — |
| 1.14 | Some resolution titles don't name the adopting meeting. | S/RES/2802(2025) | Not needed since matching moved to draft links | — |
| 1.15 | Members' names in voting data are short and upper case. | `UNITED KINGDOM`, `UNITED STATES` vs the record's "United Kingdom of Great Britain and Northern Ireland" | Longest-prefix match | `countries.CountryCodes` |

## 2. documents.un.org downloads

| # | Peculiarity | Example | Handling | Where |
|---|---|---|---|---|
| 2.1 | **Records appear weeks after the meeting.** Until then the access endpoint returns HTML instead of a PDF. | 19 of 521 catalogued records missing, almost all from S/PV.10250 on (Oct–Nov 2026) | `status = missing`; re-run `fetch.py` later | `fetch.download` |
| 2.2 | Almost every recent record is still "Provisional" and can be corrected or reissued. | 499 of 502 downloaded | `provisional` flag + text hash; `--refresh-provisional` archives changed versions in `pdf/old/` | `fetch.fetch_one` |
| 2.3 | Private meetings get an "official communiqué" instead of a verbatim record (no speeches). | S/PV.10088; 26 in all | `meeting_type = private` | `fetch.pdf_facts` |
| 2.4 | A resumed meeting is a record of its own. | S/PV.9861, S/PV.9861(Resumption1), S/PV.9861(Resumption2) | Treated as separate records | — |

## 3. PDF layout

| # | Peculiarity | Example | Handling | Where |
|---|---|---|---|---|
| 3.1 | Single column; each text block is one paragraph; the first line is indented. Margins and indents differ between years and records. | 2025: margin x≈123, indent x≈141; 2026: indent x≈147; S/PV.10204: label at x=60 | Margin estimated per record; indent relative to it | `paragraphs.left_margin` |
| 3.2 | Running header above y≈62, footer below y≈735; page 1 is a cover (President, members with their representatives, agenda) plus a correction notice and barcode. | | Header/footer dropped; cover kept as `front matter` | `paragraphs.paragraphs_of` |
| 3.3 | Paragraphs run over page breaks and arrive as two blocks. | | Merged when the first block on a page is unindented and not a heading, speaker, "(spoke in …)" or vote line | `paragraphs.paragraphs_of` |
| 3.4 | **Bold speaker names are broken by roman characters**: a roman space between bold words (2026), a roman "." or letter inside the name. | Bold run gives "Mr" for "Mr. Brown Il", "Mr." for "Mr. Vasconcelos" | Speaker name = text up to the first "(" or ":" when the paragraph opens in bold | `paragraphs._lead_bold` |
| 3.5 | Colon inside the bold name in 2026. | "**The President:**" vs "**The President** (spoke in Chinese):" | Trailing ":" stripped | `paragraphs._lead_bold` |
| 3.6 | Stray colon before the country. | "Mr. Bonnafont**:** (France) (spoke in French):" (S/PV.10098) | Leading ":" skipped (found by the speech-index cross-check) | `record._affiliation` |
| 3.7 | **Misspelt countries in headings.** | "(Franch)" S/PV.10137; "Central Africa Republic", "Kyrgyztan", "Syrian Arabic Republic" | A member is corrected only if the cover names this speaker for it AND the spelling is close (`affiliation_source = cover (heading misspelt: …)`); the rest stay unmapped in `country_names.csv` for review | `record.read_record`, `countries.py` |
| 3.8 | **Headings without a country.** Heads of State and Government, ministers, members speaking as committee chairs, sometimes ordinary representatives; also all briefers. | "President Musar:", "Mr. Ma Zhaoxu (spoke in Chinese):", "Mr. Bendjama:" (chair, S/PV.10070), "Mr. Bonnafont (spoke in French):" | Country from the cover page when the surname uniquely matches a member's representative (27 statements, `affiliation_source = cover`); briefers stay without country | `record.country_from_cover` |
| 3.9 | "spoke in" has variants and also appears mid-speech as its own paragraph when the speaker switches language. | "(spoke in Korean; English text provided by the delegation)"; "(spoke in English)" inside a Russian statement | `spoke_in` from the heading only; mid-speech switches stay in the text | `record.turns` |
| 3.10 | **Roll-call labels**: "In favour" italic but its ":" roman; a variant label; labels glued to the end of the list before; lists running over a page break. | "**Abstentions:**" instead of "Abstaining:" (S/PV.9925, 9928); "…United States of America **Against:**" (S/PV.10120); "In favour" list ending page 2 with "," (S/PV.10204) | Labels found by text; the roll call takes in unrecognised label lines, text after a glued label, and lists ending in "," | `paragraphs.VOTE_LABEL`, `record.vote_events` |
| 3.11 | "None" is a list entry; unanimous votes print only "In favour". | "Against: None" | "None" dropped; members in no list = `X` | `record.vote_events`, `count.merge_event` |
| 3.12 | Results are written in figures or words, in two phrasings. | "received 13 votes in favour, none against and **two** abstentions"; "**The result of the voting is as follows:** 11 votes in favour, 2 votes against and 2 abstentions" | Number words up to fifteen; "received" optional | `record.RESULT_COUNTS` |
| 3.13 | Vetoes in singular or plural. | "negative vote of a permanent member"; "negative **votes of two permanent members**" (S/PV.10224) | Both | `record.VETO` |
| 3.14 | The call to vote often has no symbol. | "The Council is ready to proceed to the vote on the draft resolution before it." | Symbol from the President's earlier "Members of the Council have before them document S/…" | `record._describe` |
| 3.15 | Footnotes (smaller font) exist in principle; none were found in this run. | | `is_footnote` by font size | `paragraphs.py` |
| 3.16 | **Invisible and look-alike characters**: soft hyphens left at line ends, zero-width characters, non-breaking hyphens and spaces, "ﬁ" ligatures. A rule then fails on a word that looks right. | "make state\u00ad ments before the voting" (S/PV.9925); soft hyphens in 195 paragraphs of 34 records | Removed or mapped once when the text is read; typographic quotes kept (rules accept ’ and ') | `paragraphs.clean` |
| 3.17 | A paragraph can arrive as two blocks on the same page, the second starting mid-sentence. | "…who wish to make statements" / "after the voting." (S/PV.10064) | Not merged. Harmless there (the first half keeps the block open); listed under "Near misses" in `count_report.md` | `record.near_misses` |
| 3.18 | **Speaker prefix without its colon**, or with "." instead. | "Mrs. Balta (Greece) Greece welcomes the adoption…"; "Mr. Brown II (Liberia). I have the honour…" (S/PV.10241) | The sentence table strips name + bracket groups + optional ":" or "."; the statement cut is right in both | `sentences.body_start` |
| 3.19 | Sentences broken across two paragraphs inside a statement (page breaks that 3.3 does not merge), often before a bracket. | "…Plan of Action" / "(JCPOA)." (S/PV.10001); "(resolution 2819" / "(2026))."; "a careful" / "balance of…" (S/PV.10065) | In the sentence table, a paragraph without closing punctuation, or followed by one starting in lower case, is joined to the next: 28 sentences in v1 keep a "\n\n" inside | `sentences.paragraph_units` |

## 4. Council conventions that matter for linking and positions

| # | Peculiarity | Example | Handling | Where |
|---|---|---|---|---|
| 4.1 | **One meeting can hold several votes**: procedural motion, amendments, the draft; or several separate drafts. | S/PV.9866: adjournment motion, 5 amendments, S/2025/112; S/PV.10119: Bahrain's draft (resolution 2817) and Russia's S/2026/159; S/PV.10260: S/2026/868 and 870 | Events anchored on roll calls; votes with no speaker between them form a cluster; before/after blocks link to every vote in the cluster (`link_scope = cluster`) | `record.attach_statements`, `links.py` |
| 4.2 | **Procedural votes on adopting the agenda.** In 2026 Russia and China contested the meetings of the Iran (1737) committee; the agenda was put to a vote after a debate with no "before the voting" announcement. | S/PV.10120, 10168, 10192, 10218, 10224, 10253 | `event_type = procedural` only for "provisional agenda" (the word "agenda" alone is in ordinary calls: "the item on its agenda"); flag `before_block_unannounced` | `record.PROCEDURAL` |
| 4.3 | A delegate mentioning an earlier adoption is not an event. | "…the Security Council unanimously adopted resolution 2202 (2015)…" (S/PV.9859) | Events only from roll calls and the President's paragraphs | `record.vote_events` |
| 4.4 | The President speaks for their own country "in my capacity as the representative of …", sometimes with "the". | "…representative of **the** Russian Federation" | `national` statement until "I now resume my functions"; leading "the" stripped | `record.statements`, `countries.country_key` |
| 4.5 | Group statements, often by the A3+ (the African members plus Guyana). | "on behalf of the three African members of the Security Council"; EU; Nordic countries | `speaker.on_behalf_of` from the text (first 400 characters) or the speech index, as information only: the statement counts for the speaking country; each tag is listed for review (`group_tag`) | `statements.py` |
| 4.6 | Invited non-members (rules 37/39) speak in the after-vote block. | Rwanda, Angola, DRC (2025) after S/PV.9865 | Kept, `member = false`; no positions | `record.read_record` |
| 4.7 | Explanations of vote can be followed by a debate on the same item. | | After-block ends at the President's next intervention that isn't a national statement or "give the floor to the representative of …" | `record.attach_statements` |
| 4.8 | Unanimous adoptions get explanations too, often many. | S/PV.9865 (DRC): 12; S/PV.10099 (Haiti): 11 | No special handling; relevant for the go/no-go | — |
| 4.9 | **How delegations state their vote** (rules, step 5). | "could not support the draft" (= against *or* abstained); "had to abstain"; "Denmark's vote in favour"; "By voting in favour of the resolution, we…"; "voted in **favor**" (US spelling); "voted in support of" | Cue list in `positions.CUES`, `POSSESSIVE`, `BY_VOTING`; "could not support" + "abstained" resolve to A | `positions.py` |
| 4.10 | Sentences that look like a position but aren't the speaker's own. | "we call on colleagues **to vote** against"; "colleagues **who** voted in favour"; "France regrets Russia**'s** vote against"; "We cannot support **a scheme** that…"; "Last year, Somalia voted in favour of resolution 2797" | Own-vote verb forms only; no "who/those/'s" between subject and verb; an object about the vote required; skipped when the direct object or the sentence names another vote | `positions.GAP`, `OBJ`, `about_event`, `other_document` |
| 4.11 | **Amendments referred to by ordinal or sponsor** can't be told apart within a cluster. | S/PV.9866: five amendments and the draft voted in one cluster. Guyana: "voted in support of **the third amendment** presented by the delegations of the United Kingdom, France, Slovenia, Denmark and Greece" = S/2025/116 (the third of *those sponsors*; the third overall is S/2025/115). The rules first applied it to all five amendment links: 1 right, 4 `differs` | A sentence about one amendment (singular "amendment", no symbol) in a cluster with several amendments is marked `ambiguous` and not compared; other, clear cues in the statement still count. Not resolved by ordinal + sponsors: "third" can count overall or per sponsor, and it is one case in 2025–26. Reviewed: Guyana's statement matches its votes (Nov 2026) | `positions.ambiguous`, manual review |

| 4.12 | **The President's national statement has several openings and closings.** At high-level meetings the President is a minister and says "a statement in my capacity as **Minister for Foreign Affairs** of …" (or "in my national capacity"), not "as the representative of X". Closings vary too. | 65 openings missed by the first rule. S/PV.10130 (Bahrain's draft, vetoed): the opening closed the after block, so **all 13 explanations of vote were lost**. "resume my **function** as President" (S/PV.10137), "my functions as **the** President" (S/PV.9954), "**This** meeting rose" (S/PV.10110) | Opening: "statement in my (national) capacity" → national statement of the President's country (cover page); "as Chair of the … Committee" excluded (a committee briefing). Closings written with `phrase()`. The near-miss check lists new variants | `record.NATIONAL_OPEN`, `RESUME`, `MEETING_END`, `NEAR_MISS` |
| 4.13 | A statement can name a vote of another meeting next to its own. | Russia, S/PV.10130: "voted against the draft resolution (S/2026/273)" and "we abstained during the adoption of resolution 2817 (2026)" (another meeting) → conflicting cues | When cues conflict, those from sentences naming another document are dropped if the rest agree | `positions.main` (`foreign_ref`) |

## 5. What these mean for the plan

- The record stays necessary: 1.5, 1.8 and 4.1 mean the catalogue can't give vote order, before/after,
  or roll calls of amendments, procedural votes and most failed drafts.
- Neither source is right everywhere: the catalogue errs in 1.6, 1.7 and 1.12, the PDF in 3.6, 3.7 and
  3.10. Keep both and compare them; never drop a disagreement silently.
- The critical failure in the plan (words attributed to the wrong country) shows up as 3.6, 3.7 and
  3.8. The speech-index cross-check (1.8, 1.12) and `affiliation_source` exist for this; review every
  statement whose country doesn't come from its heading.
