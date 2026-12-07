# Rules: how the pipeline reads a meeting record

**The central list of every rule the SC pipeline uses to read the verbatim records (`S/PV`).** Most
rules rely on **fixed words**: the Council's records use the same formulas in every meeting, so a
short phrase is enough to find a call to vote, a result, a block of explanations or a stated
position. This file says which phrases, what each one decides, and where the code is.

Related files: `SOURCES.md` (which field comes from the catalogue, which from the PDF),
`PECULIARITIES.md` (quirks of the sources), `GLOSSARY.md` (terms). **When you change a rule in the
code, change it here too.**

Principles:

1. **The record decides, the code does not calculate.** The outcome of a vote is what the President
   announces. We do not compute it from the counts. The counts and the catalogue are checks only
   (section 3).
2. **Phrases are matched without case** (`re.I`), unless this file says otherwise.
3. **A rule that does not match leaves an issue**, not a guess (`issues` in `vote_events`,
   list in `SOURCES.md`).

## 0. How the fixed words are matched (`paragraphs.clean`, `record.phrase`, `record.NEAR_MISS`)

Three small tools keep the rules short and tolerant, instead of one rule per variant:

| Tool | What it does | Code |
|---|---|---|
| Clean text | Once, when the PDF text is read: soft hyphens and zero-width characters removed; non-breaking hyphens/spaces and "ﬁ"/"ﬂ" mapped; one space between words. Typographic quotes stay (the app shows the text) | `paragraphs.clean` |
| `phrase()` | Writes a fixed wording with its small variants: words match across any whitespace; `(the)` = optional word; `function(s)` = optional ending; `vot*` = any ending; `{a\|b c}` = alternatives (not nested); case ignored. Example: `phrase("resume my function(s) as (the) President")`. Rules with numbers or captures in the middle (results, roll calls) stay plain regex | `record.phrase` |
| Near-miss check | For each fixed wording of the President, a loose search beside the rule. A President's remark (not its national statement) that has the loose words but fails the rule is listed in `count_report.md`, "Near misses". A person reads the list after each run; a new variant goes into the rule | `record.NEAR_MISS`, `near_misses` |

## 1. Official voting rules (what the fixed words mean)

UN Charter, **Article 27** (the Council's Provisional Rules of Procedure, rule 40, refer to it):

| Kind of vote | Adopted when | Veto possible? |
|---|---|---|
| Procedural (agenda, adjournment, rule 33 motions) | at least **9 of 15** votes in favour | no |
| All other matters (draft resolutions, amendments) | at least **9 votes in favour** and **no permanent member votes against** (China, France, Russian Federation, United Kingdom, United States) | yes |

- **An abstention by a permanent member is not a veto.** This is Council practice since 1946,
  confirmed by the ICJ (*Namibia* advisory opinion, 1971).
- **A veto exists only if the text had 9 or more votes in favour.** With fewer than 9, the text fails
  in any case. A permanent member's "no" does not change that (example: S/2026/870, 3-1-11).
- **Order of voting** (Provisional Rules 32–36): procedural motions first. Amendments before the draft
  they amend. Of several amendments, the one furthest from the original text first.
- Only the 15 Council members vote. Invited non-members (rules 37, 39) can speak but not vote.

Our three outcome values:

| `outcome` | Meaning | Rule |
|---|---|---|
| `adopted` | the text is adopted | ≥ 9 yes, and (if not procedural) no permanent member against |
| `failed` | not adopted, no veto | fewer than 9 yes |
| `vetoed` | not adopted because of a veto | ≥ 9 yes, but one or more permanent members against |

*The Charter points are from general knowledge, not from a source checked in this project. Check
the official texts before you quote them in the app: Charter Art. 27; Provisional Rules of
Procedure of the Security Council (S/96/Rev.7).*

## 2. Layout: speakers, roll calls, narration (`paragraphs.py`, `record.py` `turns`)

| What | Fixed form in the PDF | Rule | Code |
|---|---|---|---|
| Speaker turn | Paragraph starts in **bold**: `Mr. Nebenzia (Russian Federation) (spoke in Russian):` | bold run up to the first `(` or `:` = speaker name; a new name opens a new turn | `paragraphs.SPEAKER_HEAD`, `record.turns` |
| President | `The President:` / `The Acting President:` | turn has `role = presiding` | `record.turns` |
| Country of the speaker | `(France)` after the name | first bracket that is not `(spoke in …)`; a stray colon before it is tolerated (`Mr. Bonnafont: (France)`, S/PV.10098) | `record.AFFILIATION`, `_affiliation` |
| Language of the original | `(spoke in French)` | `spoke_in = French`; the English text is the UN interpretation | `record.SPOKE_IN` |
| Agenda heading | bold paragraph without a speaker name | `kind = heading`; ends the current turn and any open block | `record.turns` |
| Narration | *italic* paragraph | `kind = narration` (e.g. "The meeting rose at …") | `record.turns` |
| Roll-call labels | `In favour:` `Against:` `Abstaining:` (also `Abstentions:`, `Did not participate (in the voting):`, `Not participating:`, `Absent:`) | label paragraph; the names after it are the list | `paragraphs.VOTE_LABEL`, `record.ROLL_LABEL` |
| Cover-page noise | `This record contains the text…`, `Please recycle`, job number `25-12345 (E)` | removed | `paragraphs.COVER_NOISE` |

Roll-call names map to votes: `In favour` → `Y`, `Against` → `N`, `Abstaining`/`Abstentions` → `A`;
a member on the cover page that is in no list → `X` (`record.LABEL_VOTE`).

## 3. Vote events and their outcome (`record.py` `vote_events`, `_describe`)

**Anchor: the printed roll call.** Every roll call is one vote event. The code then looks back
(up to 11 paragraphs, stopping at a speaker or heading) for the President's call to vote, and forward (up to 3
paragraphs) for the President's result.

### 3.1 Call to vote

| Fixed words | Example | Rule | Code |
|---|---|---|---|
| `to the vote`, `proceed to the vote`, `put … to a vote`, `vote on` | "I shall now put to the vote the draft resolution contained in document S/2026/159, submitted by the Russian Federation." (S/PV.10119) | this paragraph is the call; its symbol `S/YYYY/N` is what is voted on | `VOTE_CALL`, `SYMBOL` |
| no symbol in the call | "I shall put the draft resolution to the vote now." (S/PV.9929) | take the symbol from the President's earlier "Members of the Council have before them document S/…" (same agenda item) | `_describe` |

**Type of vote**, from the words of the call (first match wins):

| Words in the call | `event_type` |
|---|---|
| `amendment` | `amendment` |
| `proposal`, `procedur…`, `adjourn`, `rule 33`, `motion`, `point of order`, `provisional agenda` | `procedural` |
| `draft resolution` (or `resolution` in the result) | `draft` |
| none of these | `other` (flagged) |

Where the catalogue knows the symbol, its type (draft / amendment) takes precedence (`count.py`).

### 3.2 Result: the fixed words that decide the outcome

The President always reads the counts first, then one of three formulas. **These formulas set
`outcome`.** The code tests them in this order; the first match wins.

| Order | Fixed words | `outcome` | Real example |
|---|---|---|---|
| 1 | `adopted as resolution N (YYYY)` (also `adopted unanimously as resolution …`) | `adopted` + resolution symbol | "The draft resolution received 13 votes in favour, none against and 2 abstentions. The draft resolution has been adopted as resolution 2817 (2026)." (S/PV.10119) |
| 1 | `(proposal / amendment / agenda) has been adopted` / `is adopted` | `adopted` (no resolution number) | procedural votes and adopted amendments |
| 2 | `negative vote(s) of a / one / two … permanent member(s)` | `vetoed` | "The proposed amendment received 9 votes in favour, 1 against and 5 abstentions. The proposed amendment has not been adopted, owing to the negative vote of a permanent member of the Council." (S/PV.9866) |
| 3 | `has not been adopted`, `was not adopted`, `failed to obtain` | `failed` | "The draft resolution received 4 votes in favour, 2 against and 9 abstentions. The draft resolution has not been adopted, having failed to obtain the required number of votes." (S/PV.10119) |
| — | none of these | empty, flag `no_outcome` | |

Order matters: a veto paragraph also contains "has not been adopted", so the veto formula (2) must
be tested before the plain failure (3).

| Fixed words | What it gives | Code |
|---|---|---|
| `N votes in favour, N against and N abstentions` (numbers as digits or words, `none`/`no` = 0; also "The result of the voting is as follows: …") | `announced` counts | `RESULT_COUNTS`, `WORD_NUM` |
| `adopted as resolution 2817 (2026)` | `resolution = S/RES/2817(2026)` | `ADOPTED_AS` |

### 3.3 Checks on the outcome (`count.py` `merge_event`)

| Check | Flag when it fails |
|---|---|
| announced counts = counted votes in the roll call / voting data | `totals_mismatch` |
| record roll call = catalogue votes, country by country | `votes_differ` (SOURCES.md, Merge status) |
| announced resolution number = catalogue link | `resolution_differs` |
| `vetoed` ⇔ catalogue veto marker (089 $a = "Veto") | `outcome_differs rule=president_announced` |
| catalogue says veto, but the text had fewer than 9 yes and failed | `outcome_differs rule=under_9_votes` (record wins; PECULIARITIES 1.7) |
| `vetoed` has at least one permanent member voting `N` | `veto_without_permanent_no` |

`vetoed_by` = the permanent members that voted `N` on a vetoed text.

### 3.4 Clusters

Votes with no Council speaker and no heading between them form one **cluster** (e.g. five amendments
and then the draft in S/PV.9866). Explanations before or after the cluster belong to all its votes
(link `scope = cluster`). Code: `attach_statements`.

## 4. Statements (`record.py` `statements`, `statements.py`)

| What | Fixed words | Rule | Code |
|---|---|---|---|
| President speaks for its own country | `in my (national) capacity as (the) representative of X` | the next paragraphs are a `national` statement of X | `record.NATIONAL` |
| … as a minister or without naming the country | `statement in my (national) capacity` (e.g. "as Minister for Foreign Affairs of …"); not `… as Chair of the … Committee` | a `national` statement of the President's country (cover page) | `record.NATIONAL_OPEN` |
| President resumes | `resume my function(s) as (the) President` (singular in S/PV.10137, "the" in S/PV.9954) | the national statement ends; this line is a presiding remark | `record.RESUME` |
| Group statement | `on behalf of <Name>` in the first 400 characters; not `my`, `our`, `its`, `their`, `the Government`, `the people`, `the President`, `the Secretary-General`; name not starting with `Government`, `Republic`, `Kingdom`, `State of`, `President`, `Prime Minister`, `Minister`; not the speaker's own country; not after "statement delivered/made" (the speaker only aligns with it) | `speaker.on_behalf_of = Name` (information only; the statement counts for the speaking country; issue `group_tag`); else the speech index's group bracket | `statements.ON_BEHALF`, `NOT_A_GROUP`, `OTHERS_STATEMENT` |

**Known fault of the group rule (not fixed):** the name must start with a capital letter. So "on
behalf of **the three** African members" (A3) does not match, and about 25 A3 statements in years
80–81 are missed. And "the resolution submitted by Bahrain on behalf of the GCC" marks the speaker
(France, Latvia in S/PV.10119) as a group statement, but there the phrase describes the sponsor.
See `../../vote_rationale_decisions.md`, "UI prototype", follow-ups.

## 5. Before and after the vote (`record.py` `attach_statements`)

A state machine walks the paragraphs: `none` → `before` → `voting` → `after` → `none`.

| Fixed words (President) | Effect | Code |
|---|---|---|
| `statement(s) / explanation(s) of vote / explain their (its) vote(s)` + `before the vot…` | opens the **before** block; speakers until the first roll call of the next cluster belong to it | `BEFORE_CALL` |
| (no such announcement) | speakers since the last vote or heading count as **before**; flag `before_block_unannounced` | `count.py` |
| last result of a cluster | opens the **after** block | `_end` |
| `… after the vot…`, `resume my function(s) as (the) President`, an opening of a national statement (section 4), `give the floor to the representative / those members / members` | the after block stays open | `AFTER_CALL`, `RESUME`, `NATIONAL`, `NATIONAL_OPEN`, `FLOOR_TO_DELEGATE` |
| any other President's remark | closes the after block | `attach_statements` |
| agenda heading, or narration `The / This meeting rose / was suspended` | closes any block | `MEETING_END` |

Only `speaker` and `national` statements are attached; the President's own remarks are not.

## 6. Stated vote (`positions.py`)

Per sentence of a member's own statement (`statements.sentences`, cut by `splitter.py`: end at `.`,
`!`, `?` before a capital letter, not after `Mr.`/`Ms.`/`No.` and other abbreviations; speaker
label not a sentence; sentences broken by a page break joined). Each cue becomes a stated vote on
its sentence (`sentences[k].stated_votes`):

1. **Subject** must be the delegation itself: `we`, `I`, `my/our delegation`, `my/our country`,
   `my/our Government`, or the country's own name (short forms: Russia, the United States / the US,
   the United Kingdom / the UK). No `who`, `which`, `those`, `colleagues`, `countries`, `members`,
   `others`, `they`, `delegations` or a possessive `'s` between subject and verb (someone else
   voting).
2. **Verb phrase**, tested in this order (first match wins):

   | Vote | Fixed words (after the subject) |
   |---|---|
   | `not_Y` (against or abstained, not clear which) | `did not / could not / cannot / was unable to / will not / would not …` + `vote in favour of / vote for / support` + the text |
   | `A` | `abstain`, `abstained`, `abstains` |
   | `N` | `voted / will vote / decided to vote / have voted …` + `against`; `oppose(d)` + the text |
   | `Y` | `voted …` + `in favour / for / yes / in support`; `supported / will support` + the text |

   "The text" = `it`, or `the/this/that/today's` + up to 4 words + `draft resolution / resolution /
   draft / text / amendment(s) / proposal`.
3. **Other forms:** `our / <Country>'s` + `vote in favour`, `positive vote` (Y), `vote against`,
   `negative vote` (N), `abstention` (A); `By voting in favour / against …` followed by the subject.
4. **Future form** (`will`, `shall`, `intend`, `going to`, `are ready to`) → `intended = true`.
5. **About this vote only:** skip the sentence if it names another vote of the meeting (symbol or
   resolution number) and not this one; or if the verb's object is another document ("voted in
   favour of resolution 2797 (2025)"). Inside a cluster: sentences with `amendment` go to amendment
   events, sentences with `proposal / procedural / adjourn / motion / postpone` to procedural ones,
   the rest to the draft.
6. **Ambiguous:** a sentence about one `amendment` without its symbol, in a cluster of several
   amendments ("the third amendment") → not compared (PECULIARITIES 4.11).
7. **Combine** several cues (for the review only; each cue is stored as its own stated vote): one
   vote → that one; `not_Y` + `A` or `not_Y` + `N` → the specific one; anything else → `conflicting`.
8. **Compare** with the recorded vote: `Y`↔`Y`, `N`↔`N`, `A`↔`A`, `not_Y`↔`N` or `A` → `consistent`,
   else `differs`. Not stored: computed on read and in `positions_review.md`.

## 7. UI prototype (`app/pages/sc_statements_page.py`)

| What | Rule |
|---|---|
| Placeholder for the reason | the sentence with the stated vote (section 6) if there is one, else the first sentence of the statement |
| Speaker prefix removed | start of text up to `(Country)` + optional `(spoke in X)` + `:` |
| First sentence | split at `.`, `!`, `?` + space + capital letter or quote; not after `Mr.`, `Mrs.`, `Ms.`, `Dr.`, `No.`, `St.` |
| Outcome label | `adopted` → "Adopted", `failed` → "Not adopted", `vetoed` → "Vetoed" (section 3.2); the page banner explains the three in one line each (section 1) |

## Robust parsing (how the rules stay few)

The record's fixed words have small variants ("function" / "functions", "as the President"). We do
not add one rule per variant:

1. Clean the text once when the PDF is read (`paragraphs.clean`).
2. Read the structure first and use few words: the country of a national statement comes from the
   cover page, not from the words.
3. A near-miss check in `count_report.md` lists the President's remarks that a loose search finds and
   the rule missed.
4. `phrase()` writes a wording with its variants in one line (section 0).

Open ideas: group the President's paragraphs by their first words to find the templates in the data;
list facts that must always be true (a roll call has 15 names); save the 10-record hand check as
regression fixtures; use an LLM as a second reader for stated votes only. Still waiting for
approval: speaker headings typeset in roman (3 of 13,309) and a speaker name that must contain a letter
(1 false turn in S/PV.10201).

## Known limits

- **One sentence splitter** (`splitter.py`), used by `count.py`, `statements.py` (the stored
  `sentences`) and the frozen table. Counts differ by scope: `count_report.md` counts sentences after
  the vote only, the frozen table also has the ones before. A change to the splitter rules changes
  all of them (bump `SPLITTER_VERSION`), and `reason/sentences.py` then stops until a new version is
  written.

- Links and positions are rule-based and not yet checked by hand (`links_review.csv`,
  `positions_review.md`); the plan's exit criteria are those manual checks.
- Stated votes: amendments named by ordinal or sponsor ("the third amendment") can't be told apart
  within a cluster; such stated votes are marked `ambiguous` (PECULIARITIES 4.11).
- A before-block without the President's announcement is taken to be the speakers since the last vote
  or heading, and flagged `before_block_unannounced`.
- After-vote blocks end at the President's next intervention that is not a national statement or a
  "give the floor to the representative of …"; a debate continuing on the same item after the
  explanations of vote may be partly counted. Check `speakers_after`.
- Layout rules were checked on the 2025 and 2026 PDFs only.
