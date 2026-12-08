"""Label statements with Claude Code subagents (no API key needed).

Each subagent gets one prompt file and nothing else: the instructions, sections 1-4 of
`REASON_GUIDELINE.md` and a batch of statements as the human annotator sees them in Label
Studio. It writes one JSON file per statement. `collect` validates the files and writes label rows
in the same format as `labelstudio.py convert`.

    python -m sc.reason.label_agents prompts --set check2 --run check2-v03-r1  # writes prompts
    # main session: one subagent per prompt file ("Read <file> and follow it exactly")
    python -m sc.reason.label_agents collect --set check2 --run check2-v03-r1
        --annotator subagent-opus

Sets: `check`, `check2` (from the Label Studio task files), `train`, `dev` (all statements of the
split), `2025` (train + dev). Never `test`: 2026 text does not go to Claude.

`--frac 0.7` labels a seeded random sample of each split. Check and check2 statements are always in
the sample, because the human labels for them allow a comparison.

    python -m sc.reason.label_agents prompts --set 2025 --frac 0.7 --run 2025-70-v03-sonnet-r1

`--exclude <label set>` leaves out the statements that label set already labels:

    python -m sc.reason.label_agents prompts --set 2025 --run 2025-30-v03-sonnet-r1
        --exclude agent_2025_2025-70-v03-sonnet-r1

The prompt files and the subagents' answer files (DATA_DIR/reason/agent_runs/<run>/) are the
interface to the subagents, so they stay files. The labels go to the label set
`agent_<set>_<run>`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from sc.common import rows_sha256
from sc.reason.labelstudio import (
    GUIDELINE,
    GUIDELINE_FILE,
    LS_DIR,
    SEED,
    load_labels,
    save_labels,
    task,
)
from sc.reason.sentences import REASON_DIR, VERSION, load_statements, table_rows

RUNS_DIR = REASON_DIR / "agent_runs"

INSTRUCTIONS = """\
# Labelling task

You label sentences for a research dataset. Use **only this file**: the guideline and the statements
below. Do not open, read or search any other file, do not use the web, and do not look up votes or
draft resolutions. Use only what the statement text says.

For each statement:
1. Read the whole statement first.
2. For each sentence, answer the question of guideline section 1 as a careful reader would.
   Sections 3 and 4 are calibration examples, not rules: do not search for a matching row.
3. Label each statement on its own. Do not let one statement change how you read another.
4. Write one JSON file for the statement with the Write tool, at the path that is given. No other
   files. The format:

```json
{"statement_id": "S/PV.1234#s5",
 "reason": [2, 3, 7],
 "key": 3,
 "why": {"2": "short why", "3": "short why", "7": "short why"},
 "no_explicit_reason": false,
 "hard": true,
 "note": "7: connected only by 'those points'?"}
```

- `reason`: the numbers of all Reason sentences, including the Key reason. Empty if none.
- `key`: optional, at most one Reason sentence that you would show first, else null.
- `why`: a few words for each Reason sentence.
- `no_explicit_reason`: true if and only if `reason` is empty.
- `hard` and `note`: as the "Hard / unsure" check mark and the note in the guideline.

When all files are written, reply with only the list of paths.

"""


def guideline_core() -> str:
    """Returns sections 1-4 of the guideline file.

    Exits if the file version differs from `GUIDELINE`.
    """
    text = GUIDELINE_FILE.read_text()
    a, b = text.index("## 1. The task"), text.index("## 5. ")
    m = re.search(r"\*\*Version ([0-9.]+)", text)
    if not m or m.group(1) != GUIDELINE:
        sys.exit(f"GUIDELINE {GUIDELINE} does not match the guideline header")
    return f"# Guideline (version {GUIDELINE}, sections 1-4)\n\n" + text[a:b]


def safe(statement_id: str) -> str:
    """Returns a statement ID that is safe to use in a file name."""
    return statement_id.replace("/", "_").replace("#", "_")


def statement_tasks(set_name: str) -> list[dict]:
    """Returns the task data of every statement in a set. Exits for `test` or unknown sets."""
    if set_name in ("check", "check2"):
        return [t["data"] for t in json.loads((LS_DIR / f"{set_name}_tasks.json").read_text())]
    splits = {"train": ("train",), "dev": ("dev",), "2025": ("train", "dev")}.get(set_name)
    if not splits:
        sys.exit(f"set {set_name!r}: only check, check2, train, dev, 2025 (never test)")
    st = load_statements()
    ids = [s for s, rows in st.items() if rows[0]["split"] in splits]
    return [task(st[s], st[s][0]["split"])["data"] for s in ids]


def sample(data: list[dict], frac: float) -> list[dict]:
    """Returns a seeded sample of round(frac * n) statements per split.

    Check and check2 statements are always in the sample.
    """
    forced = {
        t["data"]["statement_id"]
        for name in ("check", "check2")
        for t in json.loads((LS_DIR / f"{name}_tasks.json").read_text())
    }
    rng = random.Random(SEED + 3)
    keep = set()
    for split in sorted({d["set"] for d in data}):
        ids = [d["statement_id"] for d in data if d["set"] == split]
        must = [s for s in ids if s in forced]
        rest = [s for s in ids if s not in forced]
        n = max(round(frac * len(ids)), len(must))
        keep |= {*must, *rng.sample(rest, n - len(must))}
    return [d for d in data if d["statement_id"] in keep]


def render(i: int, d: dict, out: Path) -> str:
    """Renders one statement for the prompt file."""
    lines = [f"## Statement {i}: {d['statement_id']}", f"Output file: `{out}`", "", d["meta"], ""]
    lines += [f"{s['n']}: {s['text']}" for s in d["sentences"]]
    return "\n".join(lines) + "\n"


def cmd_prompts(args) -> None:
    """Writes the prompt files and the manifest of a run."""
    run_dir = RUNS_DIR / args.run
    if run_dir.exists() and not args.force:
        sys.exit(f"{run_dir} exists (--force rewrites the prompts)")
    (run_dir / "out").mkdir(parents=True, exist_ok=True)
    data = statement_tasks(args.set)
    if args.frac < 1:
        data = sample(data, args.frac)
    excluded = []
    for name in args.exclude:
        labels = load_labels(name)
        done = {r["statement_id"] for r in labels}
        excluded.append({"label_set": name, "sha256": rows_sha256(labels)})
        data = [d for d in data if d["statement_id"] not in done]
    for d in data:
        if d.get("guideline", GUIDELINE) != GUIDELINE:
            d["guideline"] = GUIDELINE  # relabel under the current guideline
    core = guideline_core()
    batches = []
    for b in range(0, len(data), args.batch):
        chunk = data[b : b + args.batch]
        parts = [INSTRUCTIONS, core, "\n# Statements\n"]
        outs = [run_dir / "out" / f"{safe(d['statement_id'])}.json" for d in chunk]
        parts += [render(i, d, o) for i, (d, o) in enumerate(zip(chunk, outs), 1)]
        text = "\n".join(parts)
        path = run_dir / f"batch_{len(batches):03d}.md"
        path.write_text(text)
        batches.append(
            {
                "prompt": str(path),
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "statement_ids": [d["statement_id"] for d in chunk],
            }
        )
    manifest = {
        "run": args.run,
        "set": args.set,
        "guideline": GUIDELINE,
        "sentences_version": VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frac": args.frac,
        "seed": SEED + 3 if args.frac < 1 else None,
        "exclude": excluded,
        "batch_size": args.batch,
        "batches": batches,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{run_dir}: {len(batches)} prompt files for {len(data)} statements")
    for b in batches:
        print(" ", b["prompt"])


def cmd_collect(args) -> None:
    """Validates the subagent output files of a run and writes the label rows."""
    run_dir = RUNS_DIR / args.run
    manifest = json.loads((run_dir / "manifest.json").read_text())
    by_id = {d["statement_id"]: d for d in statement_tasks(manifest["set"])}
    sha = {s: b["sha256"] for b in manifest["batches"] for s in b["statement_ids"]}
    frozen = {r["sentence_id"]: r for r in table_rows(manifest["sentences_version"])}
    rows, problems, missing = [], [], []
    for sid in sha:
        f = run_dir / "out" / f"{safe(sid)}.json"
        if not f.exists():
            missing.append(sid)
            continue
        try:
            a = json.loads(f.read_text())
        except json.JSONDecodeError as e:
            problems.append(f"{sid}: bad JSON ({e})")
            continue
        d = by_id[sid]
        n = len(d["sentences"])
        reason = sorted({int(k) for k in a.get("reason", [])})
        key = a.get("key")
        key = None if key is None else int(key)
        if a.get("statement_id") != sid:
            problems.append(f"{sid}: file says {a.get('statement_id')!r}")
        if any(not 0 <= k < n for k in reason):
            problems.append(f"{sid}: sentence number out of range 0-{n - 1}: {reason}")
            continue
        if key is not None and key not in reason:
            problems.append(f"{sid}: key {key} not in reason, added")
            reason = sorted({*reason, key})
        if bool(a.get("no_explicit_reason")) != (not reason):
            problems.append(f"{sid}: no_explicit_reason does not match the reason list")
        when = datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        why = {int(k): v for k, v in (a.get("why") or {}).items()}
        for s in d["sentences"]:
            k = int(s["n"])
            rows.append(
                {
                    "sentence_id": s["sid"],
                    "statement_id": sid,
                    "k": frozen[s["sid"]]["k"],
                    "set": d["set"] if d["set"] in ("train", "dev") else manifest["set"],
                    "label": int(k in reason),
                    "key": k == key,
                    "statement_no_reason": not reason,
                    "statement_hard": bool(a.get("hard")),
                    "note": a.get("note") or "",
                    "why": why.get(k, ""),
                    "annotator": args.annotator,
                    "source": "llm-subagent",
                    "guideline": manifest["guideline"],
                    "sentences_version": manifest["sentences_version"],
                    "labelled_at": when,
                    "run": manifest["run"],
                    "prompt_sha256": sha[sid],
                    "ls_task_id": None,
                    "ls_annotation_id": None,
                }
            )
    label_set = f"agent_{manifest['set']}_{manifest['run']}"
    n = save_labels(label_set, rows)
    n_st = len({r["statement_id"] for r in rows})
    print(f"label set {label_set}: {n} sentences in {n_st} statements, "
          f"{sum(r['label'] for r in rows)} Reason")  # fmt: skip
    if missing:
        print(f"  missing ({len(missing)}): {missing[:10]}")
    for p in problems:
        print("  check:", p)


def main() -> None:
    """Runs the command line."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts", help="write one prompt file per batch of statements")
    p.add_argument("--set", required=True)
    p.add_argument("--run", required=True, help="run name, e.g. check2-v03-r1")
    p.add_argument("--batch", type=int, default=5, help="statements per subagent")
    p.add_argument("--frac", type=float, default=1.0, help="seeded sample of each split")
    p.add_argument("--exclude", action="append", default=[], help="label file: skip its statements")
    p.add_argument("--force", action="store_true")
    c = sub.add_parser("collect", help="validate the JSON files and write label rows")
    c.add_argument("--run", required=True)
    c.add_argument("--annotator", required=True, help="e.g. subagent-opus")
    args = ap.parse_args()
    {"prompts": cmd_prompts, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    main()
