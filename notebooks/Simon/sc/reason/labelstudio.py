"""Step 6, labelling: Label Studio tasks for Simon, and the converter back to label rows.

Guideline: `REASON_GUIDELINE.md` (`GUIDELINE` below must match its header). Sentences: the frozen
table (`sentences.VERSION` in `sc_reason_sentences`). Every label points to a `sentence_id` there.
Labels go to `sc_reason_labels`, one `label_set` per source (`human_check`, `agent_2025_<run>`, …);
`save_labels` and `load_labels` are the only access to them.

The files in DATA_DIR/reason/labelstudio/ (config, task files and their manifests, exports) are the
interface to Label Studio, so they stay files.

Three task sets (rationale in vote_rationale_decisions.md):
- `check`: 20 train statements (2025, before 1 Nov) for the guideline check. Statements quoted in
  the guideline are left out.
- `check2`: 10 more train statements, not in `check`, for the second check (guideline v0.3).
  Own random seed, so it does not move `check` or `test`.
- `test`: 50 statements of 2026 (the test split), labelled blind by Simon. Selected on metadata
  only. This script never prints test text.

Task files are written once, because the selection must not move once labelling starts. `--force`
rewrites them.

    python -m sc.reason.labelstudio tasks
    python -m sc.reason.labelstudio convert EXPORT.json --set check  # JSON export; or check2, test
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sc.db import REASON_LABELS, db, save
from sc.reason.sentences import REASON_DIR, VERSION, load_statements, table_rows

GUIDELINE = "0.4"
GUIDELINE_FILE = Path(__file__).with_name("REASON_GUIDELINE.md")
LS_DIR = REASON_DIR / "labelstudio"
SEED = 20261123
FIRST_MEETING = "S/PV.10119"  # all its test statements come first
N_CHECK, N_CHECK2, N_TEST, MAX_CHECK_SENTENCES = 20, 10, 50, 35

REASON, KEY = "Reason", "Key reason"
NO_REASON, HARD = "No explicit reason", "Hard / unsure"

CONFIG = f"""<View>
  <Header value="$meta"/>
  <ParagraphLabels name="label" toName="sentences">
    <Label value="{REASON}" background="#2e7d32" hotkey="1"/>
    <Label value="{KEY}" background="#1565c0" hotkey="2"/>
  </ParagraphLabels>
  <Paragraphs name="sentences" value="$sentences" layout="dialogue" nameKey="n" textKey="text"/>
  <Choices name="statement" toName="sentences" choice="multiple" showInline="true">
    <Choice value="{NO_REASON}"/>
    <Choice value="{HARD}"/>
  </Choices>
  <TextArea name="note" toName="sentences" rows="2" maxSubmissions="1" editable="true"
            placeholder="sentence number: why, e.g. 6: adjacent"/>
</View>
"""

# Only for stratifying the check sets (not a label): vote word + reason word in one sentence.
VOTE_CUE = re.compile(
    r"\b(vot(e|ed|ing)|abstain(ed|ing)?|abstention|in favour|(could|can|did|will|would) not "
    r"support|cannot support|unable to support|support(ed)? (the|this|today’s|today's) (draft|text|"
    r"resolution))\b",
    re.I,
)
REASON_CUE = re.compile(
    r"\b(because|reasons?|therefore|that is why|this is why|given|in view of|owing to|premised|"
    r"reflects?|aimed)\b",
    re.I,
)


def statement_num(statement_id: str) -> int:
    """Return the number after `#s` in a statement ID."""
    return int(statement_id.rsplit("#s", 1)[1])


def save_labels(label_set: str, rows: list[dict]) -> int:
    """Writes a label set; it replaces the set's old rows.

    It stops if a stored row of the set is not in `rows` (a partial Label Studio export, missing
    agent files): labels are work that no job can make again. SC_ALLOW_DELETE=1 permits it.
    """
    docs = [{"_id": f"{label_set}/{r['sentence_id']}", "label_set": label_set, **r} for r in rows]
    return save(REASON_LABELS, docs, scope={"label_set": label_set}, max_delete=0.0, min_delete=0)


def load_labels(label_set: str) -> list[dict]:
    """Returns the rows of a label set; exits if it does not exist."""
    rows = list(db()[REASON_LABELS].find({"label_set": label_set}, {"_id": 0, "label_set": 0}))
    if not rows:
        sys.exit(f"{REASON_LABELS}: no label set {label_set!r}")
    return sorted(rows, key=lambda r: (r["statement_id"], r["k"]))


def meta(r: dict) -> str:
    """Return the one-line header Label Studio shows for a statement."""
    who = r["affiliation"] + (f" on behalf of {r['on_behalf']}" if r["on_behalf"] else "")
    when = "before the vote" if r["statement_type"] == "before" else "after the vote"
    return f"{who} · {', '.join(r['drafts'])} · {when} · {r['meeting']} · {r['date']}"


def task(rows: list[dict], set_name: str) -> dict:
    """Builds the Label Studio task for one statement."""
    r0 = rows[0]
    return {
        "data": {
            "statement_id": r0["statement_id"],
            "set": set_name,
            "guideline": GUIDELINE,
            "sentences_version": VERSION,
            "meta": meta(r0),
            "sentences": [
                {
                    "n": str(r["k"]),
                    "sid": r["sentence_id"],
                    "text": re.sub(r"\s*\n\s*\n\s*", " ", r["text"]),
                }
                for r in rows
            ],
        }
    }


def select_check(
    st: dict[str, list[dict]],
    rng: random.Random,
    n: int = N_CHECK,
    exclude: frozenset = frozenset(),
) -> list[str]:
    """Picks `n` train statement IDs, half with a vote word and a reason cue, half without.

    Args:
        st: Statements as returned by `load_statements`.
        rng: Random generator for the pick.
        n: Number of statements.
        exclude: Statement IDs that must not be picked.
    """
    quoted = set(re.findall(r"S/PV\.\d+#s\d+", GUIDELINE_FILE.read_text()))
    pool = [
        s
        for s, rows in st.items()
        if rows[0]["split"] == "train"
        and s not in quoted
        and s not in exclude
        and len(rows) <= MAX_CHECK_SENTENCES
    ]
    cue = sorted(
        s
        for s in pool
        if any(VOTE_CUE.search(r["text"]) and REASON_CUE.search(r["text"]) for r in st[s])
    )
    plain = sorted(set(pool) - set(cue))
    pick = rng.sample(cue, n // 2) + rng.sample(plain, n - n // 2)
    return sorted(pick, key=lambda s: (st[s][0]["date"], st[s][0]["meeting"], statement_num(s)))


def select_check2(st: dict[str, list[dict]], _rng: random.Random) -> list[str]:
    """Picks the `check2` statements: like `check`, but not in it."""
    check = json.loads((LS_DIR / "check_tasks.manifest.json").read_text())["statement_ids"]
    return select_check(st, random.Random(SEED + 2), N_CHECK2, frozenset(check))


def select_test(st: dict[str, list[dict]], rng: random.Random) -> list[str]:
    """Picks the test statements, using metadata only.

    Order: all statements of `FIRST_MEETING`, then one random statement per other test meeting,
    then random ones up to `N_TEST`, by date.
    """
    test = {s for s, rows in st.items() if rows[0]["split"] == "test"}
    first = sorted((s for s in test if st[s][0]["meeting"] == FIRST_MEETING), key=statement_num)
    rest = sorted(test - set(first))
    by_meeting: dict[str, list[str]] = {}
    for s in rest:
        by_meeting.setdefault(st[s][0]["meeting"], []).append(s)
    pick = [rng.choice(v) for _, v in sorted(by_meeting.items())]
    left = sorted(set(rest) - set(pick))
    pick += rng.sample(left, max(0, N_TEST - len(first) - len(pick)))
    pick.sort(key=lambda s: (st[s][0]["date"], st[s][0]["meeting"], statement_num(s)))
    return first + pick


def cmd_tasks(args) -> None:
    """Writes `config.xml` and the task and manifest files of each set."""
    LS_DIR.mkdir(parents=True, exist_ok=True)
    (LS_DIR / "exports").mkdir(exist_ok=True)
    (LS_DIR / "config.xml").write_text(CONFIG)
    st = load_statements()
    rng = random.Random(SEED)
    sets = (("check", select_check), ("test", select_test), ("check2", select_check2))
    for set_name, select in sets:
        path = LS_DIR / f"{set_name}_tasks.json"
        if path.exists() and not args.force:
            print(f"{path.name} exists, kept (--force rewrites it)")
            continue
        ids = select(st, rng)
        path.write_text(
            json.dumps([task(st[s], set_name) for s in ids], ensure_ascii=False, indent=1)
        )
        manifest = {
            "set": set_name,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sentences": f"sentences v{VERSION}",
            "guideline": GUIDELINE,
            "seed": SEED,
            "n_statements": len(ids),
            "n_sentences": sum(len(st[s]) for s in ids),
            "statement_ids": ids,
        }
        (LS_DIR / f"{set_name}_tasks.manifest.json").write_text(json.dumps(manifest, indent=1))
        meetings = Counter(st[s][0]["meeting"] for s in ids)
        types = Counter(st[s][0]["statement_type"] for s in ids)
        print(
            f"{path.name}: {len(ids)} statements, {manifest['n_sentences']} sentences, "
            f"{len(meetings)} meetings, {dict(types)}"
        )


def paragraph_index(value) -> int:
    """Returns a sentence index from an export value (int, whole float or digit string).

    Raises:
        ValueError: If the value is none of these.
    """
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, int) or (isinstance(value, str) and value.isdigit()):
        return int(value)
    raise ValueError(f"unexpected paragraph index {value!r} in the export")


def cmd_convert(args) -> None:
    """Converts a Label Studio JSON export to label rows and prints problems it finds."""
    tasks = json.loads(Path(args.export).read_text())
    frozen = {r["sentence_id"]: r for r in table_rows()}
    manifest = json.loads((LS_DIR / f"{args.set}_tasks.manifest.json").read_text())
    in_set = set(manifest["statement_ids"])
    out, problems = [], []
    for t in tasks:
        data = t["data"]
        if data["statement_id"] not in in_set:
            sys.exit(
                f"{data['statement_id']} is not in the {args.set} tasks: wrong --set or export?"
            )
        sid_of = [s["sid"] for s in data["sentences"]]
        missing = [s for s in sid_of if s not in frozen]
        if missing:
            sys.exit(
                f"{data['statement_id']}: sentences not in sentences v{VERSION}: {missing[:3]}"
            )
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            continue
        if len(anns) > 1:
            problems.append(f"{data['statement_id']}: {len(anns)} annotations, the latest is used")
        ann = max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")
        label: dict[int, str] = {}
        choices: set[str] = set()
        note = ""
        for res in ann.get("result", []):
            v = res.get("value", {})
            if res.get("type") == "paragraphlabels":
                a, b = paragraph_index(v["start"]), paragraph_index(v["end"])
                if b > a and v.get("endOffset") == 0:  # selection ends at the start of sentence b
                    b -= 1
                for i in range(a, b + 1):
                    for lab in v["paragraphlabels"]:
                        if label.get(i) != KEY:  # Key wins over Reason on the same sentence
                            label[i] = lab
            elif res.get("type") == "choices":
                choices |= set(v.get("choices", []))
            elif res.get("type") == "textarea":
                note = " | ".join(v.get("text", []))
        sid = data["statement_id"]
        n_key = sum(1 for lab in label.values() if lab == KEY)
        if n_key > 1:
            problems.append(f"{sid}: {n_key} Key reasons (at most one)")
        if not label and NO_REASON not in choices:
            problems.append(f"{sid}: no label and '{NO_REASON}' not ticked (skipped?)")
        if label and NO_REASON in choices:
            problems.append(f"{sid}: labels and '{NO_REASON}' both set")
        if HARD in choices and not note:
            problems.append(f"{sid}: '{HARD}' without a note")
        when = ann.get("updated_at") or ann.get("created_at")
        for i, s in enumerate(sid_of):
            out.append(
                {
                    "sentence_id": s,
                    "statement_id": sid,
                    "k": frozen[s]["k"],
                    "set": args.set,
                    "label": int(i in label),
                    "key": label.get(i) == KEY,
                    "statement_no_reason": NO_REASON in choices,
                    "statement_hard": HARD in choices,
                    "note": note,
                    "annotator": args.annotator,
                    "source": "human",
                    "guideline": data.get("guideline", GUIDELINE),
                    "sentences_version": VERSION,
                    "labelled_at": when,
                    "ls_task_id": t.get("id"),
                    "ls_annotation_id": ann.get("id"),
                }
            )
    label_set = f"{args.source_prefix}_{args.set}"
    n = save_labels(label_set, out)
    n_st = len({r["statement_id"] for r in out})
    n_pos = sum(r["label"] for r in out)
    n_open = len(in_set) - n_st  # the default export holds only labelled tasks
    print(
        f"label set {label_set}: {n} sentences in {n_st} labelled statements, {n_pos} Reason; "
        f"{n_open} of {len(in_set)} open"
    )
    for p in problems:
        print("  check:", p)


def main() -> None:
    """Runs the command line."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks", help="write config.xml and the check/test task files")
    t.add_argument("--force", action="store_true", help="rewrite existing task files")
    c = sub.add_parser("convert", help="Label Studio JSON export -> label set <prefix>_<set>")
    c.add_argument("export")
    c.add_argument("--set", required=True, choices=["check", "check2", "test"])
    c.add_argument("--annotator", default="simon")
    c.add_argument("--source-prefix", default="human")
    args = ap.parse_args()
    {"tasks": cmd_tasks, "convert": cmd_convert}[args.cmd](args)


if __name__ == "__main__":
    main()
