# Labelling guideline: stated reasons for a vote

**Version 0.4 (24 Nov 2026).** Write the version into every label file. A change to a rule
makes a new version (see the change log at the end). Plan: `../../vote_rationale_decisions.md`, choices 7
and 8, Reason model step 1. Sentences: the frozen table, version 1 (`sentences.py`, `sc_reason_sentences`). Tasks and
converter: `labelstudio.py`.

All examples are from the **train** split (2025, before 1 November). Do not add examples from 2026:
2026 is the test set.

v0.3 and v0.4 are the short version: sections 1–6 are in use. Appendix A keeps the detailed rules of v0.1. We
use a rule from it only if the guideline check (section 5) shows that we disagree on that case.

## 1. The task

You see one statement by a Council member. It is directly linked to a vote on a draft resolution.
The header gives the delegation, the draft symbol(s) and if the statement is before or after the
vote. The statement is split into numbered sentences.

For each sentence, decide:

> **Does this sentence give the reason (or a reason) that the member gives for its own vote on
> this draft?**

Reason sentences are true, all other sentences are false. **Use your intuition as a careful reader.**
Section 3 shows how we decided in the guideline check. It gives examples, not rules.

- Read the **whole statement first**, then label.
- Label **every** sentence that gives a reason, not only the best ones. If the reasons are in five
  sentences, label all five. The app selects the 1–3 sentences that it shows **after** the model
  (section 5). Give your "best sentence" with the optional Key reason label.
- Expect few labels: usually 0–5 sentences in a statement. This is an expectation, not a target. Do
  not remove a reason only to keep the number small.
- A sentence that only names the vote ("Based on these reasons, we voted X.") is **false**. The
  sentences that it points back to are true.
- **Do not look up the vote.** The model never sees it (choice 7). Use only what the text says.
- About 2–3 minutes per statement. If one sentence takes more than a minute, make your best guess,
  tick "Hard / unsure" and write a note.

## 2. Labels

| Sentence label | Use it when |
|---|---|
| **Reason** | The sentence gives a reason, or part of a reason, for the member's own vote on the draft. |
| **Key reason** | Optional, at most **one** per statement: the reason sentence that you would show first in the app. A Key reason is also a Reason. Give it only the Key reason label. |
| *(no label)* | All other sentences. |

| Statement check mark | Use it when |
|---|---|
| **No explicit reason** | No sentence has a label. Tick it so that the statement does not look skipped. |
| **Hard / unsure** | At least one decision was hard, or the link to the draft looks wrong. Write the sentence number(s) and why in the note, e.g. `6: adjacent` or `3-4: concession?`. |

## 3. How we decide (examples, not rules)

The question in section 1 is the only rule. This section shows how we answered it in the guideline
check, so that our intuitions agree. Do not search for the matching row and copy its answer. Read
the sentence in its statement and ask the question. A row can look the same and still be different
(a "thank you" can carry a reason, see below).

**When you are unsure, ask how the text connects the sentence to the vote.**

- A sentence that **judges the draft** (what the member finds good or missing in the text, what the
  negotiation changed or did not change, its own proposals) is connected by its topic. The member
  talks about the text that it votes on, so this is usually its reason, also when it repeats or sums
  up a criticism that the member gave just before. A neutral description of the text does not judge
  it. A complaint about a text that the member voted for argues the other way.
- A sentence that says **why the mission, panel or measure that the draft renews or creates is
  needed or good** (its role, what it achieves, what the new text lets it do) argues for the text.
  When the member voted for the text or welcomes it, this is a reason, also with no "because" (UK,
  S/PV.9860#s5:9). When the member abstained or voted against, it argues the other way (a concession,
  China, S/PV.10030#s6:1).
- A sentence about **the world** (the situation, facts, evidence, the member's policy) is connected
  only if the text makes the connection: in the vote sentence, or in a later sentence about the vote
  or the draft that points back to it ("for these reasons", "against this backdrop", "those
  points"). Without this, a reader can guess that it is a reason, but the member does not say so.
  A situation that a later sentence points back to is a reason only if the text presents the draft
  as an answer to it: the draft addresses, ends or improves that situation (Korea, S/PV.10000#s21:3–5:
  famine, then "against this backdrop" and the draft). If the text only says that the situation shows the need for
  something in the draft (for example, more monitoring), the sentence that says so is the reason and
  the situation sentences are false.
- A sentence that **only points back** ("For this reason, Denmark decided to vote against the draft
  resolution.") gives no reason itself. The sentences that it points to give the reason.
- If no sentence gives a reason, tick **"No explicit reason"**. Do not label the best sentence that
  is available: the app then shows nothing, and for this statement that is correct.

**Examples: Reason**

| Example (train) | Why |
|---|---|
| "The United Kingdom voted in favour of the draft resolution (S/2025/353) today because the intolerable situation in Gaza needs to end." (S/PV.9929#s9:0) | vote and reason in one sentence |
| "We did so because we firmly believe that UNIFIL continues to play an essential role …" (S/PV.9989#s12:2) | gives the reason for the vote sentence before it (that sentence is false) |
| "Regrettably, today's resolution … falls far short of that vision." (S/PV.9866#s22:12) | judges the draft |
| "We were unable to support such an unbalanced text." (S/PV.10030#s18:1) | the reason is in the description of the text |
| "We thank the penholders for agreeing to restore language from resolution 2752 (2024), including on due process and the focal point mechanism." (S/PV.10018#s8:8) | a thank-you, but its content is what the member got into the text |
| Famine in Gaza, then "Against this backdrop, the Republic of Korea has participated … in a new endeavour …" (S/PV.10000#s21:3–5) | facts, but the text points back to them |
| "Our vote reflects a strong commitment to maritime security in the Red Sea …" (S/PV.9958#s5:1) | names the vote and says what it stands for |
| "The vote in abstention cast by Algeria today is consistent with our previous votes …" (S/PV.9836#s15:0) | consistency is a reason |
| "Slovenia welcomes the unanimous renewal of the mandate …, which reaffirms the Security Council's unity in maintaining peace and stability …" (S/PV.10028#s11:6) | the welcome gives its grounds |
| "It is the weight of our responsibility as an elected member of the Council that led us to react …" (S/PV.9929#s19:7) | a penholder says why it made the draft |
| "Our support for the resolution was also premised on the understanding that …" (S/PV.9866#s24:6) · "Our vote in favour of this resolution aimed to contribute to …" (S/PV.9866#s26:14) | conditions and purpose |

Before the vote, "will vote against because …" is the same as "voted against because …". In a group
statement (A3+, E10 …), a reason of the group counts.

**Examples: false (no label)**

| Example (train) | Why |
|---|---|
| "Somalia voted in favour of the resolution …" (S/PV.9989#s12:1) · "For those reasons, Denmark abstained in the voting on today's resolution." (S/PV.9866#s22:18) | only the vote, no reason in the sentence |
| "We therefore welcome the unanimous support for resolution 2776 (2025)." (S/PV.9872#s5:6) | a welcome with no content |
| "That is why we must stand up against aggression whenever and wherever it occurs …" (S/PV.9866#s22:4) | a general principle, not given for this vote |
| "We are gravely concerned about the maritime attacks in the Red Sea …" (S/PV.9836#s5:3) · "This has been documented in more than 60 reports by the International Atomic Energy Agency." (S/PV.10001#s18:5) | true and relevant, but the text does not connect it to the vote |
| "Sanctions would directly hurt ordinary Iranians …", then "Pakistan therefore opposes intimidation or coercion …" (S/PV.10006#s12:14, 16) | the draft prevents sanctions, so a reader sees the connection, but the text connects it to a policy, not to the vote (Hard) |
| "The resolution just adopted renews the Mission's mandate for one year …" (S/PV.10031#s8:7) | a neutral description of the text |
| "We hope that, going forward, the penholder will constructively facilitate thorough consultations …" (S/PV.10030#s6:5) | a hope for the future |
| "Guyana therefore deeply regrets the use of the veto today …" (S/PV.10000#s14:2) | about the votes of others |
| "Despite the imperfections of that resolution, the A3+ has voted in favour of it." (S/PV.9838#s12:2) · "China supports the extension of MINURSO's mandate …" before "China therefore had to abstain" (S/PV.10030#s6:1) | argues the other way (a concession) |
| "Our vote should not be mistaken for opposition to diplomacy — quite the contrary." (S/PV.10006#s9:11) | what the vote does not mean |

A reason that is given only for a vote on an amendment or a procedural motion is not a reason for
the vote on the draft, unless the text says so.

## 4. Worked statements (train)

**China, S/PV.10030#s6, after the vote (resolution 2797 (2025)).**

| # | Sentence (short) | Label | Why |
|---|---|---|---|
| 0 | MINURSO "has made positive contributions …" | | background |
| 1 | "China supports the extension of MINURSO's mandate for one year …" | | concession, argues for the text |
| 2 | "During consultations …, China offered many constructive inputs, hoping to produce a text that was more balanced and fairer …" | Reason | what the negotiation did not give |
| 3 | "Regrettably, the resolution failed to adequately balance and take on board the concerns of all parties …" | Key reason | what the text lacks, the most direct |
| 4 | "China therefore had to abstain in the voting." | | only the vote |
| 5 | "We hope that, going forward, the penholder will …" | | hope |

**Denmark, S/PV.9866#s22, after the vote (resolution 2774 (2025)).**

| # | Sentence (short) | Label | Why |
|---|---|---|---|
| 0–11 | the Charter; "That is why we must stand up against aggression"; Ukraine; "But peace must be on the right terms." | | principle and background, not about the draft |
| 12 | "Regrettably, today's resolution … falls far short of that vision." | Reason | what the text lacks |
| 13 | "We need to reject the false equivalence between aggressor and victim." | Key reason | the most concrete point (12 is also a good choice) |
| 14–15 | "We need to reaffirm our commitment to Ukraine's sovereignty …" · "We need a peace that is comprehensive, just and lasting …" | Reason | what the text lacks |
| 16–17 | "Our amendments sought to address those issues." · "They represented the minimum …" | Reason | own amendments |
| 18 | "For those reasons, Denmark abstained in the voting on today's resolution." | | only the vote |
| 19–24 | closing words to the people of Ukraine | | |

**Somalia, S/PV.9989#s12, after the vote (resolution 2790 (2025)).**

| # | Sentence (short) | Label | Why |
|---|---|---|---|
| 0 | thanks to France, the penholder | | |
| 1 | "Somalia voted in favour of the resolution to extend the mandate of … UNIFIL." | | only the vote |
| 2 | "We did so because we firmly believe that UNIFIL continues to play an essential role …" | Key reason | "We did so because" |
| 3– | "We are aware of the grave pressures faced by the Lebanese people …" and more | | position, not given as a reason for the vote |

**Slovenia, S/PV.9993#s8, after the vote (resolution 2791 (2025)).**

| # | Sentence (short) | Label | Why |
|---|---|---|---|
| 0–1 | thanks; "We welcome today's adoption." | | |
| 2 | "Slovenia voted in favour … not because we see sanctions as an end in itself, but because they remain a necessary tool …" | Key reason | vote and reason in one sentence |
| 3 | "The Panel of Experts has provided a body of evidence of violations …, confirming the need for continued monitoring …" | Reason | "Our vote reflects just that" points back to it |
| 4 | "These violations are enabled by those who continue to supply arms …" | Reason | same |
| 5 | "Our vote reflects just that." | | only the vote |
| 6– | the Panel must be operational; the crisis beyond Darfur | | not given as a reason |

**Answers from the guideline check (v0.3).** Train statements that Simon and Claude labelled in the
first check. Only the decided sentences are in the table.

| Statement | Reason | False | Why |
|---|---|---|---|
| UK, S/PV.9866#s20 | 6, 7, 10, 12, 13, 14 | 3 | 14 has content and a vote ("our proposals making those points clear were not taken on board, and we therefore could not support"). 6, 7, 10, 12, 13 say what the text lacks ("no equivalence … in how the Council refers to this war") and are "those points". 3 is a principle. |
| Republic of Korea, S/PV.10000#s21 | 3–7 | 8 | 6 ("Against this backdrop") points back to 3–5. 8 is regret about the outcome. |
| Denmark, S/PV.10001#s18 | 12–15, 18 | 5, 17 | 17 only names the vote and points back to 12–15. 5 is evidence with no tie. |
| Pakistan, S/PV.10006#s12 | 1–7 | 0, 9, 13–16 (Hard) | 6 ("With this in mind") points back to 3–5 and has content. 13–15 (sanctions hurt) are connected by 16 to a policy, not to the vote. |
| Pakistan, S/PV.10009#s11 | 9–17, 19–20 | 18, 22 | Each gap in the text is about the draft. 17 ("these shortcomings") points back. 18 and 22 are hopes. |
| UK, S/PV.9860#s5 | 9 (Hard) | 0, 8, 11 | 9 ties the situation to the Panel that the resolution renews. 11 is a complaint about a text the UK voted for. |
| China, S/PV.10006#s7 | none | all | No explicit reason. |
| Slovenia (penholder), S/PV.9929#s19 | 7, 14, 22, 24, 25 | 13 | Why the elected members made the draft and what it is meant to do. 13 ("That is why draft resolution S/2025/353 had only one focus") explains the design of the text, not the vote. |
| Pakistan, S/PV.10018#s8 | 5, 6, 8, 11 | 4, 10 | 8 thanks the penholders for language that Pakistan wanted in the text. 4 is a general view of sanctions, 10 a welcome of the unanimity. |
| Colombia, S/PV.10031#s8 | 0 | 7, 8 | 7 describes the resolution, 8 is a call. |

## 5. How we use the labels

- **Model:** Reason and Key reason are positive (1). All other sentences are 0. The model reads the
  whole statement (never the vote) and gives each sentence a score (plan, choice 9).
- **App:** shows the 1–3 sentences with the highest scores, if they are above a threshold. The
  selection is done after the model, not by the labels.
- **Key reason:** tests if the model's top sentence is the one that a person would show first.
- **Guideline check:** Simon and Claude label the same 20 train statements independently
  (`check` tasks). We compare. Where we disagree, we add a rule (from Appendix A or a new one) and
  make a new version. Only then does Claude label train and dev. The first check (v0.2, 24 Nov 2026)
  gave kappa 0.40 and led to v0.3. Because these 20 statements are now discussed, a second, short
  check on new train statements measures v0.3: `check2`, 10 statements, 185 sentences. Simon labels
  it blind; he does not see the model labels for it first.
- **Pre-labels (24 Nov 2026):** Claude Code subagents label with sections 1–4 of this guideline in
  their prompt (`label_agents.py`). Sonnet labelled 70 % of 2025 (train and dev). The 10 statements
  in the section 4 answers table are in every prompt, so agreement on them is no test of the
  labels. Numbers: `REASON_STATUS.md`.
- **Test set:** Simon labels 50 statements of 2026 blind (`test` tasks): no pre-labels, no votes,
  S/PV.10119 first.

## 6. Label Studio

1. Start it (once installed, it is cached):
   `uvx --python 3.12 --with 'sentry-sdk<3' label-studio start` (Label Studio 1.23 fails to start
   with sentry-sdk 3). It opens http://localhost:8080. The first time, make a
   local account. Label Studio keeps its data in `~/.local/share/label-studio`, not in the repo.
2. Make the project **"Reason – guideline check (train)"**. Settings → Labeling Interface → Code:
   paste `data/sc_meeting_records/reason/labelstudio/config.xml`. Import `check_tasks.json` from the
   same folder.
3. Make the project **"Reason – test (blind)"** with the same config. Import `test_tasks.json`. Never
   import predictions into this project. Keep Task Sampling (project settings) on
   "Sequential", the default, so that S/PV.10119 comes first.
4. Label: select any part of a sentence, then press `1` (Reason) or `2` (Key reason), or select the
   label first. A selection over several sentences labels all of them. Tick the check marks, write
   the note, then **Submit**.
5. Export: Export → JSON. Save the file in `data/sc_meeting_records/reason/labelstudio/exports/`.
   Then, from `notebooks/Simon`:
   `uv run python -m sc.reason.labelstudio convert ../../data/sc_meeting_records/reason/labelstudio/exports/<file>.json --set check`
   (or `--set test`). It writes the label set `human_<set>` (`sc_reason_labels`) and lists statements that look
   skipped or have two Key reasons.

## Appendix A. Detailed rules of v0.1 (not in use)

These are the rules of v0.1, without changes. They are **not** part of v0.2 or v0.3. We use a rule from here
only if the guideline check shows that we disagree on that case; then it moves into sections 1–4 as
a new version.

Differences from v0.2: v0.1 had a second label, "Reason (needs context)" (C), and gave it to the tie
sentence ("For those reasons, Denmark abstained" was C). In v0.2 there is one label (plus the
optional Key reason), and the tie sentence is false. In the tables below, read R and C as Reason,
except for tie sentences. v0.1 answered D1 (no linking word) with "No"; v0.2 says "intuition, tick
Hard, note `adjacent`". D4 (two labels) is answered: one label.

### A.1 The task

You see one statement by a Council member that is linked to a vote on a draft resolution. The header
gives the delegation, the draft symbol(s) and if the statement is before or after the vote. The
statement is split into numbered sentences.

For each sentence, answer one question:

> **Does this sentence state a reason that the delegation gives for its own vote on the linked draft?**

Then give the statement one check mark (section A.3).

- Read the **whole statement first**, then label.
- **Do not look up the vote.** The model never sees it (choice 7). You can use what the text itself
  says ("we abstained").
- The label is for the **whole sentence**. In Label Studio, select any part of the sentence.
- Speed: about 2–3 minutes per statement. If you think about one sentence for longer than a minute,
  tick "Hard / unsure" and write a note.

### A.2 Sentence labels

| Label | Use it when | Example (train) |
|---|---|---|
| **Reason** | The sentence states a reason **and** ties it to the vote by itself. You can read it alone and see "the delegation voted X because of Y". | "The United Kingdom voted in favour of the draft resolution (S/2025/353) today because the intolerable situation in Gaza needs to end." (S/PV.9929#s9:0) |
| **Reason (needs context)** | The sentence is part of a stated reason, but only **together with a neighbouring sentence**: the tie is in another sentence, or the sentence points to a reason in another sentence. | "For those reasons, Denmark abstained in the voting on today's resolution." (S/PV.9866#s22:18)  ·  "We did so because we firmly believe that UNIFIL continues to play an essential role …" (S/PV.9989#s12:2) |
| *(no label)* | All other sentences. | |

For the model, both labels are **positive**. The second label tells us how much the model needs
context (plan, Reason model steps 5 and 7).

### A.3 Statement check marks

| Check mark | Use it when |
|---|---|
| **No explicit reason** | You read the whole statement and no sentence has a label. Tick it so that the statement does not look skipped. |
| **Hard / unsure** | At least one sentence was a hard decision, or the link to the draft looks wrong. Write the sentence number(s) and the reason in the note, e.g. `s6: tie? "position remains the same"`. |

### A.4 The tie to the vote

A sentence is positive only if the text **explicitly** ties a reason to the delegation's own vote
(choice 8). These are the ties:

| Tie | Form | Label |
|---|---|---|
| **T1, in the sentence** | A vote word (voted, abstained, supported the text, could not support, our vote, our support for the resolution, will vote against) and a reason word in the same sentence: because, as, since, given, in view of, owing to, in order to, aimed to, premised on, driven by, reflects, took into consideration, "not because … but because …". | **Reason** |
| **T2, back reference** | A sentence that names the vote and points back: "for these/those reasons", "therefore", "that is why", "in light of that", "consequently", "our vote reflects just that". | The tie sentence **and** its block (section A.5): **Reason (needs context)** |
| **T3, forward reference** | A vote sentence, then "We did so because …", "This is because …", "The reason is …". | The "because" sentence: **Reason (needs context)**. The bare vote sentence before it: no label. |
| **T4, "could not support a text that …"** | The reason is in a description of the text inside the vote sentence: "We were unable to support such an unbalanced text." | **Reason** |

A **vote sentence alone** ("Somalia voted in favour of the resolution.") has no reason and gets no
label. "Support" must mean the vote on the linked draft. Support for a mission, a process or a policy
is not a vote ("Somalia supports this extension." is a position, not a reason).

### A.5 The block of a back reference (T2)

"For those reasons, we abstained" points back to earlier sentences. The block is:

1. Start at the sentence directly before the tie sentence and go back.
2. Include each sentence that **gives grounds for the decision that the tie sentence names**: what the
   text does or lacks, what the negotiation failed to include, what the vote is meant to achieve, the
   delegation's amendments or proposals.
3. **Stop** at the first sentence that is:
   - a thank-you, a greeting, a procedural remark or a welcome of the adoption,
   - general background or a general principle that does not mention the draft, the negotiation or
     the vote,
   - a concession that argues the other way ("China supports the extension of MINURSO's mandate"
     before "China therefore had to abstain"),
   - an earlier tie sentence (its own block starts there).
4. The block is **contiguous**. Do not skip a sentence in the middle.
5. If the block is longer than 6 sentences, or you cannot say where it starts, label your best guess
   and tick "Hard / unsure".

### A.6 Not a reason (unless the text ties it to the vote)

| Type | Example (train) |
|---|---|
| Thanks to the penholder, welcome of the adoption or of unanimity | "We therefore welcome the unanimous support for resolution 2776 (2025)." (S/PV.9872#s5:6). Note: "therefore" does not make this a tie, because the sentence does not name the delegation's own vote. |
| Policy position or general principle | "That is why we must stand up against aggression whenever and wherever it occurs …" (S/PV.9866#s22:4) · "We therefore support all actions that are conducive to strengthening the effectiveness of the United Nations arms embargo on Libya." (S/PV.9925#s13:5) |
| Description of the text or the mandate | "… which renews the Al-Shabaab sanctions regime …" with no reason word |
| Calls on parties, hopes for the future | "We hope that, going forward, the penholder will constructively facilitate thorough consultations …" (S/PV.10030#s6:5) |
| Regret about the outcome or about the votes of others (veto) | "Guyana therefore deeply regrets the use of the veto today …" (S/PV.10000#s14:2) · "Regrettably, it was not adopted owing to the non-concurring vote of a permanent member." (S/PV.10000#s15:1) |
| Reservation or concession: a complaint about the text although the delegation voted for it | "Despite the imperfections of that resolution, the A3+ has voted in favour of it." (S/PV.9838#s12:2) · "While we voted today to adopt the resolution …, I want to express the United States' continued frustration with …" (S/PV.10029#s5:3) |
| What the vote does *not* mean | "Our vote should not be mistaken for opposition to diplomacy — quite the contrary." (S/PV.10006#s9:11) |
| Criticism of the process or of others with no tie | "We were also astonished at the approach taken by the informal penholders …" (S/PV.10030#s18:2) |
| Reasons for a vote on an **amendment** or a procedural motion only | Label only if the text also ties them to the vote on the linked draft. |

### A.7 Special cases

- **Before the vote.** "will vote against because …" counts like "voted against because …"
  ("For these reasons, the United States of America will vote against the draft resolution …",
  S/PV.10000#s4:42, T2).
- **Group statements** (A3+, E10 …). A reason of the group counts. The speaker is a member of the group.
- **Several drafts in one statement.** Label a reason only if it is for the draft in the header. If you
  cannot tell which draft, label your best guess and tick "Hard / unsure".
- **Conditions and understandings** count: "Our support for the resolution was also premised on the
  understanding that …" (S/PV.9866#s24:6, T1).
- **Procedural or strategic reasons** count: "Sierra Leone therefore voted against the draft
  resolution because it was clear that it would not attract the support of the vast majority of
  Council members …" (S/PV.10001#s19:14, T1).
- **Purpose of the vote** counts: "Our vote in favour of this resolution aimed to contribute to
  ensuring that all parties cease hostilities …" (S/PV.9866#s26:14, T1).
- **Penholders** explain the text they wrote. That is a description, not a reason, unless the text
  ties it to the vote.

### A.8 Worked statements (answer key)

Labels: **R** = Reason, **C** = Reason (needs context), blank = no label.

**Denmark, S/PV.9866#s22, after the vote (resolution 2774 (2025)).** T2 with a long block.

| # | Sentence (short) | Label | Why |
|---|---|---|---|
| 0–3 | "the Charter … is protection …" | | general principle |
| 4 | "That is why we must stand up against aggression …" | | "that is why" ties a policy, not the vote |
| 5–11 | stood with Ukraine; welcomes efforts; "peace must be on the right terms" | | background, no mention of the draft (stop) |
| 12 | "Regrettably, today's resolution … falls far short of that vision." | C | block start: what the text lacks |
| 13–15 | "We need to reject the false equivalence …" (3 sentences) | C | what the text lacks |
| 16–17 | "Our amendments sought to address those issues. …" | C | own amendments |
| 18 | "For those reasons, Denmark abstained in the voting on today's resolution." | C | T2 tie |
| 19–24 | closing to the people of Ukraine | | |

**China, S/PV.10030#s6, after the vote (resolution 2797 (2025)).** T2, the block stops at a concession.

| # | Sentence (short) | Label | Why |
|---|---|---|---|
| 1 | "China supports the extension of MINURSO's mandate …" | | concession (argues the other way): stop |
| 2 | "During consultations …, China offered many constructive inputs, hoping to produce a text that was more balanced …" | C | what the negotiation did not give (borderline, included) |
| 3 | "Regrettably, the resolution failed to adequately balance … the concerns of all parties …" | C | what the text lacks |
| 4 | "China therefore had to abstain in the voting." | C | T2 tie |
| 5–11 | hopes, general position on Western Sahara | | |

**Somalia, S/PV.9989#s12, after the vote (resolution 2790 (2025)).** T3.

| # | Sentence (short) | Label | Why |
|---|---|---|---|
| 1 | "Somalia voted in favour of the resolution to extend the mandate of UNIFIL." | | vote only |
| 2 | "We did so because we firmly believe that UNIFIL continues to play an essential role …" | C | T3: needs sentence 1 for "did so" |
| 3–6 | "UNIFIL's presence remains a critical element …" | | no tie (elaboration without a reason word) |
| 7 | "Somalia supports this extension." | | position, no reason |

**Denmark, S/PV.10006#s9, after the vote (draft S/2025/539).** Two ties, two blocks.

| # | Sentence (short) | Label | Why |
|---|---|---|---|
| 2 | "we regret that the intensive diplomatic efforts … have not borne fruit" | | background |
| 3 | "We have still not seen the necessary steps from Iran that would enable us to support an extension …, as today's draft resolution … had proposed." | R | T1/T4: support of this draft + reason |
| 4 | "It is also problematic that the draft resolution did not call for Iran's return to full cooperation with the IAEA." | C | block of 6 |
| 5 | "Adopting today's draft resolution would serve only to prolong a situation that is fundamentally untenable." | C | block of 6 |
| 6 | "Therefore, Denmark's position remains the same today as last week." | C + Hard | T2 tie, but "position" only implies the vote |
| 7–9 | Iran's nuclear programme; non-compliance; "there was no alternative" | C | block of 10, stops at the earlier tie (6) |
| 10 | "For these reasons, Denmark voted against this draft resolution." | C | T2 tie |
| 11 | "Our vote should not be mistaken for opposition to diplomacy …" | | what the vote does not mean |
| 12 | "It is because we value genuine negotiations that we could not support a text that … undermined …" | R | T1 |
| 13–14 | "Extending deadlines does not strengthen diplomacy. Delays do not encourage compromise." | | no tie (see decision D1) |

**Slovenia, S/PV.9993#s8, after the vote (resolution 2791 (2025)).** T1, then T2 with "our vote reflects".

| # | Sentence (short) | Label | Why |
|---|---|---|---|
| 0–1 | thanks; "We welcome today's adoption." | | |
| 2 | "Slovenia voted in favour … not because we see sanctions as an end in itself, but because they remain a necessary tool …" | R | T1 |
| 3 | "The Panel of Experts has provided a body of evidence of violations …, confirming the need for continued monitoring …" | C | block of 5 |
| 4 | "These violations are enabled by those who continue to supply arms …" | C | block of 5 |
| 5 | "Our vote reflects just that." | C | T2 tie |
| 6–8 | Panel must be operational; crisis beyond Darfur | | no tie |

Also in train, short answers:

| Sentence | Label |
|---|---|
| "The A3+ supported resolution 2776 (2025), which renews … , because we continue to ascribe importance to those elements …" (S/PV.9872#s5:7) | R |
| "We were unable to support such an unbalanced text." (S/PV.10030#s18:1) | R (T4) |
| "Our vote also took into consideration the principles enshrined in the Charter …" (S/PV.9865#s5:2) | R |
| "Greece voted in favour, given the urgency of the security situation in Haiti …" (S/PV.10009#s14:1) | R |
| "We therefore support this resolution's general call for a pacific settlement of the dispute …" (S/PV.9866#s25:6) | none + Hard (see D3) |

### A.9 Open decisions of v0.1 (D4 answered in v0.2, D1 in v0.3, see above)

| # | Question | Draft answer | Why |
|---|---|---|---|
| D1 | A vote sentence and a criticism of the text stand next to each other, **with no linking word** ("We abstained. The text ignores X."). Is the criticism a reason? | **No.** Tick "Hard / unsure" and write `adjacent` in the note, so we can count how often this happens. | Choice 8 says *explicit*. If this case is frequent, a later version can count it as "Reason (needs context)". |
| D2 | The block rule of section A.5 (contiguous, stops at background, concession or an earlier tie, Hard above 6 sentences). | **As written.** | Gives one answer for most statements. The alternative, "label only the tie sentence", shows the reader "For those reasons, we abstained" without the reasons. |
| D3 | Support for an element of the text, with no vote word ("We support this resolution's call for X"). | **No**, unless a vote word ties it ("we voted in favour as it calls for X"). Tick Hard if unsure. | Precision first: it endorses content, but it does not say that this is why they voted. |
| D4 | Two labels (R and C) or one? | **Two.** | C costs one extra click and shows if the model needs the context. |

## Change log

| Version | Date | Change |
|---|---|---|
| 0.1 | 2026-11-23 | First draft. Label "Reason (needs previous sentence)" from the first Label Studio sketch renamed to "Reason (needs context)", because a block before a T2 tie needs the *next* sentence. |
| 0.2 | 2026-11-23 | Simplified after Simon's review: intuition first, Simon's task text as section 1. One label (Reason) plus an optional Key reason (one per statement); "Reason (needs context)" removed. A sentence that only names the vote is false. Label every reason sentence; the app selects 1–3 after the model. D1: intuition, tick Hard, note `adjacent`. v0.1 rules moved to Appendix A. |
| 0.3 | 2026-11-24 | After the first guideline check (20 train statements, kappa 0.40; Claude labelled whole argument chains, Simon labelled situation sentences with no tie). Main rule in section 3: sentences about the draft are Reason with no linking word (answers D1); sentences about the world are Reason only if a later sentence about the vote or the draft points back to them, or if they are in the vote sentence; a linking sentence is Reason only if it has content. No tie anywhere: "No explicit reason". A welcome with grounds in the same sentence is Reason. Answers from the check added to section 4. |
| 0.3 (amended) | 2026-11-24 | Same day, before any labelling with v0.3: section 3 rewritten as examples with a "Why" column instead of case rules, after Simon's review ("no hard rules like thanks → false"). The section 1 question is the only rule; the connection test helps in unsure cases. Simon's decisions added to section 4: penholder motives are a reason (S/PV.9929#s19), a thank-you for language in the text is a reason (S/PV.10018#s8:8), a connection only to a policy is false + Hard (S/PV.10006#s12:13–16), "those points" includes S/PV.9866#s20:6, 7, 10. |
| 0.4 | 2026-11-24 | After check 2 (Simon blind, 10 train statements, kappa 0.52–0.59 against the LLM labels; the LLMs marked about 40 % more sentences). Simon's decisions, in section 3 as text (no check 2 sentence is quoted in sections 1–4, so that check 2 stays a test): (1) a sentence that judges the draft is a reason also when it repeats a criticism just given (S/PV.10006#s17:9–10: Reason; Simon's own labels were a slip); (2) a situation that a later sentence points back to is a reason only if the text presents the draft as an answer to it (S/PV.9860#s4: 9 Reason, 7–8 false); (3) why the mission or measure that the draft renews or creates is needed or good is a reason when the member supports the text (S/PV.10030#s11:1–3 and S/PV.10009#s5:17, 26: Reason). Unchanged: a sentence that only points back to the vote ("It is also the reason we voted against", S/PV.10001#s23:5) stays false (Simon: a toss-up); pride or purpose framing of a vote (S/PV.10009#s5:0, 29) stays as section 3 says (an edge case). |
| 0.4 (result) | 2026-11-24 | Sonnet with v0.4 on check 2: kappa 0.56 against Simon (v0.3: 0.59), recall 0.90, precision 0.47, 38 Reason (v0.3: 27). Fixes S/PV.9860#s4 and S/PV.10030#s11, but rule (3) makes Sonnet label too much in supportive statements. Not used for training labels yet (`sc/README.md`, "Guideline v0.4"). |
