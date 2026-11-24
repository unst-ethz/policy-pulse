"""The sentence splitter of the SC scripts: one set of rules for counting and for labelling.

`count.py` and `positions.py` call `sentence_texts()`, and the frozen sentence table of the reason
model is built with `split_sentences()`. A change to the rules changes all of them (the frozen-table
check in reason/sentences.py stops until a new version is written).

Per statement:
1. The speaker prefix ("Mr. Nebenzia (Russian Federation) (spoke in Russian): ") is removed.
2. A blank line ends a paragraph, and a paragraph ends a sentence, unless the PDF broke the
   sentence at a page break. Such a sentence keeps its blank line, so offsets stay exact.
3. A sentence ends at . ! ? (plus closing quotes or brackets) followed by a space and a capital, an
   opening quote or a bracket. Not after an abbreviation ("Mr. President", "U.S.") or an initial.
4. Every fragment is kept, even "Thank you.".
"""

from __future__ import annotations

import re

SPLITTER_VERSION = "1"

# Candidate sentence end: . ! ? (repeated), closing quotes/brackets, then space + (opening quote or
# bracket) + capital. The check for abbreviations is done in code (variable-width look-behind).
END = re.compile(r"[.!?]+[”\"’)\]]*(?=\s+[“\"‘(\[]?[A-Z])")
# Lower-case words before "." that do not end a sentence when a capital follows.
ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "st", "no", "nos", "art", "arts", "para", "paras", "p", "pp",
    "vol", "ch", "sect", "e.g", "i.e", "vs", "jr", "sr", "gen", "lt", "col", "amb", "h.e", "u.s",
    "u.k", "u.n", "fig", "op", "cf", "approx", "v",
}  # fmt: skip
# A paragraph that ends like this closes a sentence; otherwise the PDF broke it (page break).
PARA_END = re.compile(r"[.!?…:;][”\"’)\]]*$")


def body_start(text: str, speaker: str | None) -> int:
    """Returns the offset after the speaker prefix, or 0 if the text lacks it."""
    if not speaker or not text.startswith(speaker):
        return 0
    # Name, bracket groups ("(Greece)"), then usually ":". PDF quirks: missing, or "." (S/PV.10241).
    m = re.compile(re.escape(speaker) + r"(?:\s*\([^)\n]*\))*\s*[:.]?\s+").match(text)
    return m.end() if m else 0


def is_abbreviation(text: str, dot: int) -> bool:
    """Returns True if the "." at `dot` ends an abbreviation or an initial, not a sentence."""
    word = text[:dot].rsplit(None, 1)[-1] if text[:dot].strip() else ""
    word = word.lstrip('(“"‘[')
    return word.lower() in ABBREVIATIONS or bool(re.fullmatch(r"[A-Z]", word))


def paragraph_units(text: str, start: int) -> list[tuple[int, int, int]]:
    """Splits text into blocks of (first paragraph index, start, end).

    A paragraph that the PDF broke mid-sentence (no closing punctuation, or the next one starts in
    lower case) is joined to the next.
    """
    blocks, a = [], start
    for sep in [*re.finditer(r"\n\s*\n", text[start:]), None]:
        b = start + sep.start() if sep else len(text)
        seg = text[a:b]
        if seg.strip():
            blocks.append((a + len(seg) - len(seg.lstrip()), b - (len(seg) - len(seg.rstrip()))))
        if sep:
            a = start + sep.end()
    units: list[list[int]] = []
    for i, (a, b) in enumerate(blocks):
        if units:
            prev = text[units[-1][1] : units[-1][2]]
            broken = not PARA_END.search(prev) or (
                prev.endswith(".") and is_abbreviation(prev, len(prev) - 1)
            )
            if broken or text[a : a + 1].islower():
                units[-1][2] = b
                continue
        units.append([i, a, b])
    return [tuple(u) for u in units]


def split_sentences(text: str, start: int = 0) -> list[tuple[int, int, int]]:
    """Splits text[start:] into sentences of (paragraph index, start, end).

    Offsets index into `text`. The paragraph index counts after broken paragraphs are joined.
    """
    out = []
    for para, (_, a, b) in enumerate(paragraph_units(text, start)):
        block, cut = text[a:b], 0
        for m in END.finditer(block):
            if m.group() == "." and is_abbreviation(block, m.start()):
                continue
            out.append((para, a + cut, a + m.end()))
            cut = m.end()
        out.append((para, a + cut, b))
    trimmed = []
    for p, a, b in out:
        seg = text[a:b]
        a2 = a + len(seg) - len(seg.lstrip())
        b2 = b - (len(seg) - len(seg.rstrip()))
        if b2 > a2:
            trimmed.append((p, a2, b2))
    return trimmed


def sentence_texts(text: str, speaker: str | None = None) -> list[str]:
    """Returns the sentences of a statement as plain strings.

    The speaker prefix is removed when `speaker` is given. Page-break joins become a space.
    """
    return [
        re.sub(r"\s*\n\s*", " ", text[a:b])
        for _, a, b in split_sentences(text, body_start(text, speaker))
    ]
