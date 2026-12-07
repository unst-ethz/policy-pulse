"""Cut SC meeting-record PDFs into paragraphs, in the layout of the GA 79 corpus.

    uv run --with pymupdf python -m sc.ingest.paragraphs            # all downloaded records
    uv run --with pymupdf python -m sc.ingest.paragraphs S/PV.9866  # just these

Output (see FIELD_DICTIONARY.md); the records of the run replace their old rows:
- `sc_meeting_pages`       one document per record: `_id` = symbol, `pages` (raw text per page)
- `sc_meeting_paragraphs`  one document per paragraph: `symbol, para, page, style, lead_bold, kind,
                           is_footnote, boxes, text`

SC records are single-column. Each PDF text block is one paragraph; a paragraph's first line is
indented, which is how a paragraph that runs over a page break is told apart from a new one.
Running headers/footers (symbol, date, page "2/13", job number) are dropped; page 1 (cover:
President, members, agenda) is kept with `kind = "front matter"`, without the correction notice
and barcode.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections import Counter

import pymupdf

from sc.common import natural_key, pdf_path
from sc.db import MEETING_PAGES, MEETING_PARAGRAPHS, MEETINGS, db, save

HEADER_MAX_Y = 62  # running header (symbol, agenda title, date) sits above this on pages 2+
FOOTER_MIN_Y = 735  # page number "2/13" and job number sit below this
INDENT_MIN = 8  # points; first-line indent is ~18-24 pt
FOOTNOTE_MAX_SIZE = 9.5  # body text is ~10.1 pt, footnotes ~8.6 pt

VOTE_LABEL = re.compile(
    r"^(In favour|Against|Abstaining|Abstentions|Did not participate(?: in the voting)?"
    r"|Not participating|Absent)\s*:\s*$",
    re.I,
)
COVER_NOISE = re.compile(
    r"^(This record contains the text|Accessible document|Please recycle|\d{2}-\d{5} \(E\)|\*\d+\*)"
)

BOLD, ITALIC = 16, 2


def _spans(block: dict) -> list[dict]:
    return [s for line in block["lines"] for s in line["spans"]]


def _style(spans: list[dict]) -> str:
    inked = [s for s in spans if s["text"].strip()]
    if inked and all(s["flags"] & BOLD for s in inked):
        return "bold"
    if inked and all(s["flags"] & ITALIC for s in inked):
        return "italic"
    return "regular"


SPEAKER_HEAD = re.compile(r"^([^():]{2,80}?)\s*(?=\(|:)")


def _lead_bold(spans: list[dict], text: str) -> str | None:
    """The speaker name a paragraph opens with: it starts in bold and runs to the first '(' or ':'.

    The PDFs sometimes set a '.' or a single letter of the name in roman, so the bold run alone
    can cut a name short ("Mr" for "Mr. Brown Il"); the text up to the bracket/colon cannot.
    """
    inked = [s for s in spans if s["text"].strip()]
    if not inked or not inked[0]["flags"] & BOLD or all(s["flags"] & BOLD for s in inked):
        return None
    m = SPEAKER_HEAD.match(text)
    if m:
        return m.group(1).strip()
    lead = []
    for s in spans:
        if s["text"].strip() and not s["flags"] & BOLD:
            break
        lead.append(s["text"])
    return clean("".join(lead)).rstrip(" :") or None


# Invisible or look-alike characters the PDFs use. Removed once here so that no rule downstream has
# to allow for them: a soft hyphen at a line end left "state\u00ad ments before the voting"
# (S/PV.9925), which no pattern matched. Typographic quotes and apostrophes stay (the app shows
# the text); rules accept both ’ and '.
SOFT_BREAK = re.compile(r"\u00ad\s*|[\u200b\u200c\u200d\u2060\ufeff]")  # soft hyphen, zero-width
LOOK_ALIKE = str.maketrans(
    {"\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u202f": " ", "\ufb01": "fi", "\ufb02": "fl"}
)  # (non-breaking) hyphens, no-break spaces, ligatures. Not NFKC: it would turn "…" into "..."


def clean(text: str) -> str:
    """NFC, no soft hyphens or zero-width characters, look-alikes mapped, single spaces."""
    text = SOFT_BREAK.sub("", unicodedata.normalize("NFC", text)).translate(LOOK_ALIKE)
    return " ".join(text.split())


def _text(block: dict) -> str:
    lines = ["".join(s["text"] for s in line["spans"]) for line in block["lines"]]
    text = clean(" ".join(line.strip() for line in lines))
    return re.sub(r"(\w)- (\w)", r"\1-\2", text)  # keep compound words split at line ends intact


def left_margin(doc: pymupdf.Document) -> float:
    """Most common line start on body pages: the left edge of unindented text."""
    starts = Counter()
    for page in doc.pages(1 if len(doc) > 1 else 0):
        for b in page.get_text("dict")["blocks"]:
            if b["type"] == 0:
                for line in b["lines"]:
                    if line["spans"] and "".join(s["text"] for s in line["spans"]).strip():
                        starts[round(line["bbox"][0])] += 1
    return float(starts.most_common(1)[0][0]) if starts else 72.0


def paragraphs_of(symbol: str, doc: pymupdf.Document) -> list[dict]:
    """Returns the paragraphs of one record PDF, without running headers and footers."""
    margin = left_margin(doc)
    paras: list[dict] = []
    prev_kind = None
    for pno, page in enumerate(doc):
        first_on_page = True
        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            text = _text(b)
            if not text:
                continue
            x0, y0, x1, y1 = b["bbox"]
            if pno > 0 and (y0 < HEADER_MAX_Y or y0 > FOOTER_MIN_Y):
                continue
            if pno == 0 and (COVER_NOISE.match(text) or y0 > FOOTER_MIN_Y):
                continue
            spans = _spans(b)
            sizes = [s["size"] for s in spans if s["text"].strip()]
            size = sorted(sizes)[len(sizes) // 2] if sizes else 0
            style = _style(spans)
            lead = _lead_bold(spans, text)
            first_line_x = b["lines"][0]["bbox"][0]
            indented = first_line_x - margin > INDENT_MIN
            box = [pno + 1, round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]

            if pno == 0:
                kind = "front matter"
            elif lead is None and VOTE_LABEL.match(text):  # "In favour" is italic, ":" often not
                kind = "vote label"
            elif prev_kind == "vote label":
                kind = "vote list"
            else:
                kind = "text"
            is_footnote = pno > 0 and 0 < size < FOOTNOTE_MAX_SIZE

            # A paragraph that continues from the previous page: first block on the page, not
            # indented, no speaker name, not a "(spoke in …)" or vote line.
            continues = (
                pno > 0
                and first_on_page
                and paras
                and paras[-1]["page"] < pno + 1
                and paras[-1]["kind"] == "text"
                and kind == "text"
                and not indented
                and lead is None
                and style != "bold"
                and not text.startswith("(")
                and not is_footnote
            )
            first_on_page = False
            if continues:
                prev = paras[-1]
                prev["text"] = f"{prev['text']} {text}"
                prev["boxes"].append(box)
                if prev["style"] != style:
                    prev["style"] = "regular"
                prev_kind = kind
                continue

            paras.append(
                {
                    "symbol": symbol,
                    "para": len(paras) + 1,
                    "page": pno + 1,
                    "style": style,
                    "lead_bold": lead,
                    "kind": kind,
                    "is_footnote": is_footnote,
                    "boxes": [box],
                    "text": text,
                }
            )
            prev_kind = kind
    return paras


def main() -> None:
    """Cuts the downloaded PDFs into paragraphs and writes them."""
    wanted = set(sys.argv[1:])
    downloaded = db()[MEETINGS].find({"sources.ods.status": "downloaded"}, {"_id": 1})
    symbols = sorted((m["_id"] for m in downloaded if not wanted or m["_id"] in wanted),
                     key=natural_key)  # fmt: skip
    n_p = 0
    for symbol in symbols:
        with pymupdf.open(pdf_path(symbol)) as doc:
            save(MEETING_PAGES, [{"_id": symbol, "pages": [page.get_text() for page in doc]}])
            paras = [{"_id": f"{symbol}#p{p['para']}", **p} for p in paragraphs_of(symbol, doc)]
        n_p += save(MEETING_PARAGRAPHS, paras, scope={"symbol": symbol})
    print(f"{len(symbols)} records processed, {n_p} paragraphs")


if __name__ == "__main__":
    main()
