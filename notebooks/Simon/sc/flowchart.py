"""Draw sources_flowchart.svg: per step, what comes from the catalogue and what from the PDF.

    python flowchart.py      # rewrites sources_flowchart.svg next to this file

Edit ROWS when a step changes. No dependencies.
"""

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).with_name("sources_flowchart.svg")
W = 1320
LBL = (20, 125)  # step label column x0, x1
L = (140, 520)  # catalogue lane
M = (565, 895)  # processing lane
R = (940, 1300)  # PDF lane
LH, PAD, GAP = 17, 13, 26

ROWS = [
    ("Step 0", "Fetch",
     ["Meeting list (record type B03):", "symbol, date, title, agenda"],
     ["fetch.py", "downloads the PDFs →", "→ meetings.jsonl, pdf/"],
     ["Downloaded PDF: provisional or final,", "page count, text hash"], "down"),
    ("Step 0", "Catalogue",
     ["Drafts and amendments (B02): title, sponsors,", "amends, meeting, resolution, veto marker",
      "Voting data (B23): votes per country", "Speech index (B22): who spoke at which meeting"],
     ["catalog.py", "→ catalog_drafts / _votes / _speeches"],
     None, ""),
    ("Read", "the PDF",
     None,
     ["paragraphs.py + record.py", "text reading, no join", "→ meeting_paragraphs"],
     ["Fonts and positions → paragraphs", "Cover page: 15 members, President,",
      "representatives", "Speaker headings and statement text",
      "Call to vote → roll call → result"], ""),
    ("Step 1", "Count",
     ["What was voted on: kind, title, sponsors", "Resolution number",
      "Votes per country where voting data", "exists (70 of 90 votes)"],
     ["count.py", "JOIN on draft + meeting", "→ vote_events, event_votes",
      "cross-checks → count_report.md"],
     ["Order of the votes in the meeting", "Outcome as announced",
      "Roll calls the catalogue lacks: amendments,",
      "procedural votes, failed drafts (20 of 90)"], ""),
    ("Step 2", "Parse",
     ["Speech index: group statement", "(only as a fallback)"],
     ["statements.py", "→ statements.jsonl"],
     ["Speaker, country, “spoke in”, text", "“on behalf of <group>”",
      "Country from the cover page when", "the heading has none"], ""),
    ("Step 4", "Countries",
     ["Country names in the voting data", "+ app database: member_states names"],
     ["countries.py", "name lookup", "→ country_names.csv  [REVIEW]"],
     ["Country names as printed", "(with typos, e.g. “Kyrgyztan”)"], ""),
    ("Step 3", "Link",
     ["Draft and resolution of each vote", "(through vote_events)"],
     ["links.py", "JOIN on the order of the record",
      "→ statement_links,", "links_review.csv  [REVIEW]"],
     ["Before / after blocks, clusters", "“statements before the voting”"], ""),
    ("Step 5", "Position",
     ["Recorded vote: voting data", "(else the record’s roll call)"],
     ["positions.py", "rules on the text + compare",
      "→ statement_positions,", "positions_review.md  [REVIEW]"],
     ["Sentences like “we abstained”,", "“we voted against”"], ""),
    ("Step 6", "Reasons (not built)",
     None,
     ["people label, then a model", "→ reason sentences"],
     ["Sentences after the vote"], ""),
]

STY = {
    "cat": ("#e7f0fb", "#3b6fb6"),
    "pdf": ("#fdf0e2", "#c26a1f"),
    "mid": ("#f1f1f1", "#555555"),
    "none": ("#ffffff", "#bbbbbb"),
}

out = []


def box(x0, x1, y, h, kind, lines, bold_first=False, dashed=False):
    fill, stroke = STY[kind]
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    out.append(f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="{h}" rx="8" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="1.5"{dash}/>')
    ty = y + PAD + 12
    for i, t in enumerate(lines):
        w = ' font-weight="bold"' if bold_first and i == 0 else ""
        col = ' fill="#1f7a3a" font-weight="bold"' if "[REVIEW]" in t else ""
        out.append(f'<text x="{x0 + 12}" y="{ty}"{w}{col}>{escape(t)}</text>')
        ty += LH


def arrow(x0, y0, x1, y1, color="#555555"):
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{color}" '
               f'stroke-width="1.8" marker-end="url(#a{color[1:]})"/>')


# header
y = 20
out.append(f'<text x="{W / 2}" y="{y + 18}" text-anchor="middle" font-size="20" font-weight="bold">'
           "SC pipeline: what comes from structured data, what from the PDF</text>")
y += 44
heads = [(L, "cat", "Catalogue (structured)", "UN library MARC API"),
         (M, "mid", "Scripts and outputs", "joins, checks, tables"),
         (R, "pdf", "Meeting record PDF (text)", "documents.un.org, S/PV.…")]
for (x0, x1), k, t1, t2 in heads:
    fill, stroke = STY[k]
    out.append(f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="48" rx="8" fill="{stroke}"/>')
    out.append(f'<text x="{(x0 + x1) / 2}" y="{y + 21}" text-anchor="middle" fill="#ffffff" '
               f'font-weight="bold" font-size="15">{escape(t1)}</text>')
    out.append(f'<text x="{(x0 + x1) / 2}" y="{y + 39}" text-anchor="middle" fill="#ffffff">'
               f"{escape(t2)}</text>")
y += 48 + GAP

prev_mid_bottom = None
for step, name, left, mid, right, special in ROWS:
    n = max(len(left or ["—"]), len(mid), len(right or ["—"]))
    h = 2 * PAD + 12 + LH * (n - 1) + 4
    cy = y + h / 2
    out.append(f'<text x="{LBL[0]}" y="{cy - 2}" font-weight="bold" font-size="14">{step}</text>')
    out.append(f'<text x="{LBL[0]}" y="{cy + 15}">{escape(name)}</text>')
    box(*L, y, h, "cat" if left else "none", left or ["(nothing)"], dashed=not left)
    box(*M, y, h, "mid", mid, bold_first=True)
    box(*R, y, h, "pdf" if right else "none", right or ["(nothing)"], dashed=not right)
    if left:
        arrow(L[1], cy, M[0] - 4, cy, STY["cat"][1])
    if right and special == "down":
        arrow(M[1], cy, R[0] - 4, cy, STY["pdf"][1])  # fetch.py writes the PDF
    elif right:
        arrow(R[0], cy, M[1] + 4, cy, STY["pdf"][1])
    if prev_mid_bottom is not None:
        mx = (M[0] + M[1]) / 2
        arrow(mx, prev_mid_bottom, mx, y - 4)
    prev_mid_bottom = y + h
    y += h + GAP

# legend
y += 4
items = [("cat", "from the catalogue (structured)"), ("pdf", "read from the PDF text"),
         ("mid", "script: join / check / table")]
x = 140
for k, t in items:
    fill, stroke = STY[k]
    out.append(f'<rect x="{x}" y="{y}" width="22" height="16" rx="3" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="1.5"/>')
    out.append(f'<text x="{x + 30}" y="{y + 13}">{escape(t)}</text>')
    x += 290
out.append(f'<text x="{x}" y="{y + 13}" fill="#1f7a3a" font-weight="bold">[REVIEW]</text>')
out.append(f'<text x="{x + 72}" y="{y + 13}">= a person checks this file</text>')
H = y + 40

svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
    'font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#222222">\n'
    "<defs>"
    + "".join(
        f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
        for c in {s for _, s in STY.values()}
    )
    + "</defs>\n"
    f'<rect width="{W}" height="{H}" fill="#ffffff"/>\n' + "\n".join(out) + "\n</svg>\n"
)
open(OUT, "w", encoding="utf-8").write(svg)
print(OUT, W, H)
