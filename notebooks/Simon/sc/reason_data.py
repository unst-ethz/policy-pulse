"""Step 6, data for the Reason sentence classifier: label file + sentence table -> token windows.

A statement becomes one or more windows of whole sentences (model A in vote_rationale_decisions.md):

    [CLS] After the vote. [SEP] s0 [SEP] s1 [SEP] ... [SEP]

The header says only before/after the vote (no delegation, no vote, no draft). The classifier head
reads the `[SEP]` that closes each sentence. A window has at most `max_len` tokens; when a statement
is longer, the next window starts about halfway into the previous one, so most sentences are seen
twice (the model then averages their logits).

Labels come from one or more label files (default: the Sonnet pre-labels of all of 2025, the 70 %
and the 30 % run; a statement must not be in two files). Only train and dev are
loaded for training; `load_unlabelled("test")` is for `predict` and writes no text anywhere.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from common import read_jsonl
from labelstudio import LABELS_DIR, SENTENCES, load_statements

DEFAULT_LABELS = [
    LABELS_DIR / "agent_2025_2025-70-v03-sonnet-r1.jsonl",
    LABELS_DIR / "agent_2025_2025-30-v03-sonnet-r1.jsonl",
]
MAX_SENTENCE_TOKENS = 250  # longest 2025 sentence: 165 tokens; longer ones are cut


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Statement:
    statement_id: str
    split: str
    header: str
    sentence_ids: list[str]
    texts: list[str]
    text_sha256: list[str]
    labels: list[int] | None = None  # None: not labelled (predict only)
    key: int | None = None


@dataclass
class Window:
    statement_id: str
    input_ids: list[int]
    sep_positions: list[int]  # position of the [SEP] after each sentence in this window
    ks: list[int]  # sentence index in the statement for each position
    labels: list[int] = field(default_factory=list)


def header(statement_type: str) -> str:
    return "Before the vote." if statement_type == "before" else "After the vote."


def _statement(rows: list[dict], split: str) -> Statement:
    return Statement(
        statement_id=rows[0]["statement_id"],
        split=split,
        header=header(rows[0]["statement_type"]),
        sentence_ids=[r["sentence_id"] for r in rows],
        texts=[r["text"] for r in rows],
        text_sha256=[r["text_sha256"] for r in rows],
    )


def load_labelled(label_files: Path | list[Path] = DEFAULT_LABELS) -> dict[str, list[Statement]]:
    """Statements with labels, by split ("train", "dev"). Test labels are never loaded here."""
    if isinstance(label_files, Path):
        label_files = [label_files]
    st = load_statements()
    by_statement: dict[str, list[dict]] = {}
    source: dict[str, str] = {}
    for label_file in label_files:
        for r in read_jsonl(label_file):
            sid = r["statement_id"]
            if source.setdefault(sid, label_file.name) != label_file.name:
                raise ValueError(f"{sid} is in {source[sid]} and in {label_file.name}")
            by_statement.setdefault(sid, []).append(r)
    label_file = Path(", ".join(f.name for f in label_files))  # for the messages below
    out: dict[str, list[Statement]] = {"train": [], "dev": []}
    for sid, labs in sorted(by_statement.items()):
        rows = st[sid]
        split = rows[0]["split"]
        if split not in out:
            raise ValueError(f"{label_file.name}: {sid} is in split {split!r}; only train and dev")
        lab = {r["sentence_id"]: r for r in labs}
        if set(lab) != {r["sentence_id"] for r in rows}:
            raise ValueError(f"{label_file.name}: {sid} does not label every sentence")
        s = _statement(rows, split)
        s.labels = [int(lab[x]["label"]) for x in s.sentence_ids]
        keys = [i for i, x in enumerate(s.sentence_ids) if lab[x]["key"]]
        s.key = keys[0] if keys else None
        out[split].append(s)
    return out


def load_unlabelled(split: str) -> list[Statement]:
    """All statements of a split, without labels (for `predict`)."""
    st = load_statements()
    return [_statement(rows, split) for rows in st.values() if rows[0]["split"] == split]


def windows(statement: Statement, tok, max_len: int = 512) -> list[Window]:
    cls, sep = tok.cls_token_id, tok.sep_token_id
    head = [cls, *tok(statement.header, add_special_tokens=False)["input_ids"], sep]
    sents = [
        tok(t, add_special_tokens=False)["input_ids"][:MAX_SENTENCE_TOKENS] for t in statement.texts
    ]
    cost = [len(s) + 1 for s in sents]  # sentence + its closing [SEP]
    budget = max_len - len(head)
    out, start, n = [], 0, len(sents)
    while start < n:
        end, used = start, 0
        while end < n and used + cost[end] <= budget:
            used += cost[end]
            end += 1
        end = max(end, start + 1)  # cannot happen with the cut above, but always progress
        ids, seps = list(head), []
        for k in range(start, end):
            ids += sents[k] + [sep]
            seps.append(len(ids) - 1)
        ks = list(range(start, end))
        labels = [statement.labels[k] for k in ks] if statement.labels is not None else []
        out.append(Window(statement.statement_id, ids, seps, ks, labels))
        if end == n:
            break
        # next window starts at the first sentence past half of this window's tokens
        acc, nxt = 0, start
        while nxt < end and acc < used / 2:
            acc += cost[nxt]
            nxt += 1
        start = min(max(nxt, start + 1), end)
    return out


def sentences_table_sha() -> str:
    return sha256_file(SENTENCES)
