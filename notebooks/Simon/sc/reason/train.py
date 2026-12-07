"""Step 6, the Reason sentence classifier (model A in vote_rationale_decisions.md).

    uv run --group reason python -m sc.reason.train zeroshot                 # NLI baseline on dev
    uv run --group reason python -m sc.reason.train train --name A --seeds 1 2 3
    uv run --group reason python -m sc.reason.train train --name smoke --limit 10 --epochs 1
        --no-save
    uv run --group reason python -m sc.reason.train report                   # table of all runs
    uv run --group reason python -m sc.reason.train predict --run A-s1 --split dev

Model A puts a linear head on the `[SEP]` after each sentence (windows: data.py) and trains
with BCE. The base model is DeBERTa-v3-base (NLI), pinned to one commit. The best epoch is chosen by
average precision on dev. Details: vote_rationale_decisions.md.

Dev labels are the teacher's (Sonnet pre-labels), so dev measures agreement with the teacher, not
truth. `predict` writes scores only, never text: `sentences[k].reason_score` and
`derived.reason_run` of the statements (the page shows them). Scores of another run, and older
scores of the same split, are removed first.

Outputs:
    sc_reason_runs, `_id` = run: `config` (args, model + commit, label-set and table SHA-256,
        versions), `metrics` (one row per epoch, dev), `dev_predictions` (best epoch, no text)
    statements: the scores of `predict`
    DATA_DIR/reason/models/<run>/            encoder/ (safetensors + tokenizer), head.pt (files)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time

import numpy as np
import torch
import transformers
from pymongo import UpdateOne
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from sc.common import now, rows_sha256
from sc.db import REASON_RUNS, REASON_VERSIONS, STATEMENTS, clear, db, job_done
from sc.reason.data import (
    DEFAULT_LABELS,
    Statement,
    Window,
    load_labelled,
    load_unlabelled,
    windows,
)
from sc.reason.labelstudio import load_labels
from sc.reason.sentences import REASON_DIR, VERSION

BASE_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c"
BASE_REVISION = "eff31bcd5e3d26a4246264878a14e937cc5d7fc0"
MODELS_DIR = REASON_DIR / "models"
THRESHOLD = 0.5  # the page's cut-off; not a calibrated threshold yet
HYPOTHESIS = "The speaker gives a reason for how their country voted."

transformers.logging.set_verbosity_error()


# ---------------------------------------------------------------------------------------- model


class SentenceTagger(nn.Module):
    """Encoder + linear head on the [SEP] that closes each sentence."""

    def __init__(self, encoder: nn.Module, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask, batch_idx, positions):
        """Returns one logit per sentence, read at the given [SEP] positions."""
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(self.drop(h[batch_idx, positions])).squeeze(-1)


def collate(batch: list[Window], pad_id: int, device) -> dict:
    """Pads windows into tensors; `meta` lists (statement_id, k) for each sentence."""
    width = max(len(w.input_ids) for w in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    b_idx, pos, labels, meta = [], [], [], []
    for i, w in enumerate(batch):
        ids[i, : len(w.input_ids)] = torch.tensor(w.input_ids)
        mask[i, : len(w.input_ids)] = 1
        b_idx += [i] * len(w.sep_positions)
        pos += w.sep_positions
        labels += w.labels
        meta += [(w.statement_id, k) for k in w.ks]
    out = {
        "input_ids": ids.to(device),
        "attention_mask": mask.to(device),
        "batch_idx": torch.tensor(b_idx, device=device),
        "positions": torch.tensor(pos, device=device),
        "meta": meta,
    }
    if labels:
        out["labels"] = torch.tensor(labels, dtype=torch.float, device=device)
    return out


def autocast(device, enabled: bool):
    """Returns a bfloat16 autocast context."""
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def score(model, wins: list[Window], tok, device, bf16: bool, bs: int = 16) -> dict:
    """Returns (mean logit, number of windows) per (statement_id, k)."""
    model.eval()
    acc: dict[tuple[str, int], list[float]] = {}
    for b in range(0, len(wins), bs):
        batch = collate(wins[b : b + bs], tok.pad_token_id, device)
        with autocast(device, bf16):
            logits = model(**{k: v for k, v in batch.items() if k not in ("meta", "labels")})
        for m, z in zip(batch["meta"], logits.float().cpu().tolist()):
            acc.setdefault(m, []).append(z)
    return {m: (float(np.mean(v)), len(v)) for m, v in acc.items()}


# -------------------------------------------------------------------------------------- metrics


def metrics(statements: list[Statement], probs: dict[str, np.ndarray]) -> dict:
    """Returns sentence-level and statement-level metrics at threshold 0.5."""
    y = np.concatenate([s.labels for s in statements])
    p = np.concatenate([probs[s.statement_id] for s in statements])
    pred = (p >= 0.5).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    with_reason = [s for s in statements if any(s.labels)]
    with_key = [s for s in statements if s.key is not None]
    no_reason = [s for s in statements if not any(s.labels)]
    top = {s.statement_id: int(np.argmax(probs[s.statement_id])) for s in statements}
    return {
        "ap": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision@0.5": float(prec),
        "recall@0.5": float(rec),
        "f1@0.5": float(f1),
        "kappa@0.5": float(cohen_kappa_score(y, pred)),
        "p@1": float(np.mean([s.labels[top[s.statement_id]] for s in with_reason])),
        "key@1": float(np.mean([top[s.statement_id] == s.key for s in with_key])),
        "none_correct@0.5": (
            float(np.mean([probs[s.statement_id].max() < 0.5 for s in no_reason]))
            if no_reason
            else None
        ),
        "n_sentences": int(len(y)),
        "n_reason": int(y.sum()),
        "n_statements": len(statements),
        "n_no_reason_statements": len(no_reason),
    }


# -------------------------------------------------------------------------------------- helpers


def inputs(args) -> dict:
    """Returns the label sets and the sentence table a run uses, with their SHA-256."""
    return {
        "labels": args.labels,
        "labels_sha256": [rows_sha256(load_labels(name)) for name in args.labels],
        "sentences_version": VERSION,
        "sentences_sha256": db()[REASON_VERSIONS].find_one({"_id": VERSION})["sha256"],
    }


def save_run(run: str, **fields) -> None:
    """Sets fields of a run's document (`config`, `metrics`, `dev_predictions`)."""
    db()[REASON_RUNS].update_one({"_id": run}, {"$set": fields}, upsert=True)


def git_state() -> dict:
    """Returns the git commit and whether the tree is dirty."""

    def run(*cmd):
        r = subprocess.run(["git", *cmd], capture_output=True, text=True, cwd=REASON_DIR.parent)
        return r.stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def versions(device) -> dict:
    """Returns library versions and the device name."""
    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }


def set_seed(seed: int) -> None:
    """Seeds Python, NumPy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str):
    """Returns a torch device; "auto" picks CUDA if available."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def data(args) -> tuple[list[Statement], list[Statement]]:
    """Loads the train and dev statements (first `--limit` of each, if set)."""
    sets = load_labelled(args.labels)
    train, dev = sets["train"], sets["dev"]
    if args.limit:
        train, dev = train[: args.limit], dev[: args.limit]
    return train, dev


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Returns the logistic function of x."""
    return 1 / (1 + np.exp(-x))


def per_statement(statements: list[Statement], scored: dict) -> dict[str, np.ndarray]:
    """Returns sentence probabilities per statement from `score` output."""
    return {
        s.statement_id: sigmoid(
            np.array([scored[(s.statement_id, k)][0] for k in range(len(s.texts))])
        )
        for s in statements
    }


# ------------------------------------------------------------------------------------- zeroshot


@torch.no_grad()
def cmd_zeroshot(args) -> None:
    """Scores dev with the NLI model, without training, and writes a run."""
    device = get_device(args.device)
    _, dev = data(args)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.float32
    ).to(device)
    model.eval()
    entail = model.config.label2id["entailment"]
    pairs = [(s, k, f"{s.header} {t}") for s in dev for k, t in enumerate(s.texts)]
    out: dict[tuple[str, int], float] = {}
    for b in range(0, len(pairs), 32):
        chunk = pairs[b : b + 32]
        enc = tok(
            [c[2] for c in chunk],
            [args.hypothesis] * len(chunk),
            truncation="only_first",
            max_length=512,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with autocast(device, args.bf16):
            prob = model(**enc).logits.float().softmax(-1)[:, entail].cpu().tolist()
        for (s, k, _), p in zip(chunk, prob):
            out[(s.statement_id, k)] = p
    probs = {
        s.statement_id: np.array([out[(s.statement_id, k)] for k in range(len(s.texts))])
        for s in dev
    }
    m = metrics(dev, probs)
    run = args.name
    config = {
        "run": run,
        "kind": "zeroshot",
        "created": now(),
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "hypothesis": args.hypothesis,
        "premise": "header + ' ' + sentence",
        **inputs(args),
        "git": git_state(),
        "versions": versions(device),
    }
    db()[REASON_RUNS].replace_one(
        {"_id": run},
        {"config": config, "metrics": [{"epoch": None, "split": "dev", **m}],
         "dev_predictions": list(prediction_rows(dev, probs, None, run))},
        upsert=True,
    )  # fmt: skip
    print(json.dumps(m, indent=1))


def prediction_rows(statements: list[Statement], probs: dict, scored: dict | None, run: str):
    """Yields one prediction row per sentence. Rows hold no text."""
    for s in statements:
        for k, sid in enumerate(s.sentence_ids):
            row = {
                "sentence_id": sid,
                "statement_id": s.statement_id,
                "k": k,
                "prob": round(float(probs[s.statement_id][k]), 6),
            }
            if scored is not None:
                z, n = scored[(s.statement_id, k)]
                row |= {"logit": round(z, 5), "n_windows": n}
            if s.labels is not None:
                row |= {"label": s.labels[k], "key": s.key == k}
            row |= {
                "run": run,
                "base_model": BASE_MODEL,
                "base_revision": BASE_REVISION,
                "threshold": None,  # set in calibration, not here
                "text_sha256": s.text_sha256[k],
            }
            yield row


# ---------------------------------------------------------------------------------------- train


def train_one(args, seed: int, train: list[Statement], dev: list[Statement]) -> dict:
    """Trains one seed, writes the run files and returns the metrics of the best dev epoch."""
    run = f"{args.name}-s{seed}"
    if db()[REASON_RUNS].find_one({"_id": run}) and not args.force:
        sys.exit(f"run {run} exists (--force overwrites)")
    device = get_device(args.device)
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    encoder = AutoModel.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.float32)
    if args.grad_checkpointing:
        encoder.gradient_checkpointing_enable()
    model = SentenceTagger(encoder, args.dropout).to(device)

    train_w = [w for s in train for w in windows(s, tok, args.max_len)]
    dev_w = [w for s in dev for w in windows(s, tok, args.max_len)]
    n_pos = sum(sum(s.labels) for s in train)
    n_neg = sum(len(s.labels) for s in train) - n_pos
    pos_weight = n_neg / max(n_pos, 1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))

    no_decay = ("bias", "LayerNorm.weight", "layernorm.weight", "norm.weight")
    enc_named = list(model.encoder.named_parameters())
    groups = [
        {
            "params": [p for n, p in enc_named if not n.endswith(no_decay)],
            "lr": args.lr,
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in enc_named if n.endswith(no_decay)],
            "lr": args.lr,
            "weight_decay": 0.0,
        },
        {
            "params": list(model.head.parameters()),
            "lr": args.head_lr,
            "weight_decay": args.weight_decay,
        },
    ]
    opt = torch.optim.AdamW(groups)
    steps_per_epoch = math.ceil(math.ceil(len(train_w) / args.batch) / args.accum)
    total = steps_per_epoch * args.epochs
    warm = int(args.warmup * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / max(warm, 1) if s < warm else max(0.0, (total - s) / max(total - warm, 1))
        ),
    )

    config = {
        "run": run,
        "kind": "A",
        "created": now(),
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "seed": seed,
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "input": "[CLS] <Before|After> the vote. [SEP] s0 [SEP] s1 [SEP] ...; head on each [SEP]",
        **inputs(args),
        "n_train": {
            "statements": len(train),
            "sentences": n_pos + n_neg,
            "reason": n_pos,
            "windows": len(train_w),
        },
        "n_dev": {
            "statements": len(dev),
            "sentences": sum(len(s.labels) for s in dev),
            "reason": sum(sum(s.labels) for s in dev),
            "windows": len(dev_w),
        },
        "pos_weight": pos_weight,
        "optimizer_steps": total,
        "git": git_state(),
        "versions": versions(device),
    }
    db()[REASON_RUNS].replace_one({"_id": run}, {"config": config, "metrics": []}, upsert=True)
    print(
        f"{run}: {len(train_w)} train windows, {len(dev_w)} dev windows, "
        f"pos_weight {pos_weight:.2f}, {total} steps on {config['versions']['device']}"
    )

    rng = random.Random(seed)
    history, best, best_state, best_probs, best_scored = [], -1.0, None, None, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        order = list(range(len(train_w)))
        rng.shuffle(order)
        batches = [order[b : b + args.batch] for b in range(0, len(order), args.batch)]
        opt.zero_grad(set_to_none=True)
        for i, idx in enumerate(batches):
            batch = collate([train_w[j] for j in idx], tok.pad_token_id, device)
            with autocast(device, args.bf16):
                logits = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["batch_idx"],
                    batch["positions"],
                )
            loss = loss_fn(logits.float(), batch["labels"])
            (loss / args.accum).backward()
            losses.append(loss.item())
            if (i + 1) % args.accum == 0 or i + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        scored = score(model, dev_w, tok, device, args.bf16)
        probs = per_statement(dev, scored)
        m = {
            "epoch": epoch,
            "split": "dev",
            "train_loss": float(np.mean(losses)),
            **metrics(dev, probs),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(m)
        save_run(run, metrics=history)
        flag = ""
        if m["ap"] > best:
            best, best_probs, best_scored, flag = m["ap"], probs, scored, " *"
            if args.save:
                best_state = {
                    k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                }
        print(
            f"  epoch {epoch:2d} loss {m['train_loss']:.4f} AP {m['ap']:.3f} "
            f"AUC {m['roc_auc']:.3f} "
            f"F1 {m['f1@0.5']:.3f} kappa {m['kappa@0.5']:.3f} P@1 {m['p@1']:.3f} "
            f"Key@1 {m['key@1']:.3f} ({m['seconds']}s){flag}"
        )

    best_epoch = max(history, key=lambda r: r["ap"])["epoch"]
    config |= {"finished": now(), "best_epoch": best_epoch}
    save_run(
        run, config=config, dev_predictions=list(prediction_rows(dev, best_probs, best_scored, run))
    )
    if args.save and best_state is not None:
        model.load_state_dict(best_state)
        out = MODELS_DIR / run
        model.encoder.save_pretrained(out / "encoder")
        tok.save_pretrained(out / "encoder")
        torch.save(model.head.state_dict(), out / "head.pt")
        (out / "reason_model.json").write_text(
            json.dumps(
                {
                    "run": run,
                    "base_model": BASE_MODEL,
                    "base_revision": BASE_REVISION,
                    "best_epoch": best_epoch,
                    "max_len": args.max_len,
                    "dropout": args.dropout,
                },
                indent=1,
            )
        )
        print(f"  saved {out}")
    del model, opt
    torch.cuda.empty_cache()
    return history[best_epoch - 1]


def cmd_train(args) -> None:
    """Trains one run per seed and prints the best epoch of each."""
    train, dev = data(args)
    best = {seed: train_one(args, seed, train, dev) for seed in args.seeds}
    print_table({f"{args.name}-s{s}": m for s, m in best.items()})


# -------------------------------------------------------------------------------------- predict


def load_model(run: str, device):
    """Returns (model, tokenizer, info) of a saved run."""
    d = MODELS_DIR / run
    info = json.loads((d / "reason_model.json").read_text())
    tok = AutoTokenizer.from_pretrained(d / "encoder")
    model = SentenceTagger(
        AutoModel.from_pretrained(d / "encoder", dtype=torch.float32), info["dropout"]
    )
    model.head.load_state_dict(torch.load(d / "head.pt", map_location="cpu"))
    return model.to(device), tok, info


def cmd_predict(args) -> None:
    """Scores every sentence of a split and writes the scores into the statements."""
    device = get_device(args.device)
    model, tok, info = load_model(args.run, device)
    statements = load_unlabelled(args.split)
    wins = [w for s in statements for w in windows(s, tok, info["max_len"])]
    scored = score(model, wins, tok, device, args.bf16)
    probs = per_statement(statements, scored)

    stored = {
        d["_id"]: d
        for d in db()[STATEMENTS].find(
            {"_id": {"$in": [s.statement_id for s in statements]}},
            ["text_sha256", "splitter_version", "sentences.text"],
        )
    }
    at, ops, changed = now(), [], 0
    for s in statements:
        d = stored.get(s.statement_id)
        # A score goes to sentence k only if sentence k is still the scored sentence. The text hash
        # alone is not enough: a new splitter keeps the text but moves the sentence indices.
        if (
            not d
            or d["text_sha256"] != s.text_sha256[0]
            or [x["text"] for x in d["sentences"]] != s.texts
        ):
            changed += 1  # the statement or its sentences changed since the frozen table: no score
            continue
        update = {f"sentences.{k}.reason_score": round(float(p), 6)
                  for k, p in enumerate(probs[s.statement_id])}  # fmt: skip
        update["derived.reason_run"] = {
            "run": args.run, "split": args.split, "model": BASE_MODEL, "threshold": THRESHOLD,
            "splitter_version": d["splitter_version"], "text_sha256": d["text_sha256"],
            "scored_at": at,
        }  # fmt: skip
        ops.append(UpdateOne({"_id": s.statement_id}, {"$set": update}))
    other = {"$or": [{"derived.reason_run.run": {"$ne": args.run}},
                     {"derived.reason_run.split": args.split}]}  # fmt: skip
    clear(["sentences.$[].reason_score", "derived.reason_run"], other)
    if ops:
        db()[STATEMENTS].bulk_write(ops, ordered=False)
    print(f"run {args.run}, {args.split}: scores in {len(ops)} statements"
          + (f"; {changed} skipped (text or sentences changed)" if changed else ""))  # fmt: skip
    job_done(f"predict_{args.split}", run=args.run, statements=len(ops), skipped=changed)


# --------------------------------------------------------------------------------------- report

COLS = [
    "ap",
    "roc_auc",
    "precision@0.5",
    "recall@0.5",
    "f1@0.5",
    "kappa@0.5",
    "p@1",
    "key@1",
    "none_correct@0.5",
]


def print_table(best: dict[str, dict]) -> None:
    """Prints one row of metrics per run."""
    print(f"{'run':24s} {'ep':>3s} " + " ".join(f"{c.replace('@0.5', ''):>8s}" for c in COLS))
    for run, m in best.items():
        cells = " ".join(f"{m[c]:8.3f}" if m.get(c) is not None else f"{'-':>8s}" for c in COLS)
        print(f"{run:24s} {str(m.get('epoch') or '-'):>3s} {cells}")


def cmd_report(args) -> None:
    """Prints the best epoch of each run and the mean and SD over seeds."""
    best = {}
    runs = db()[REASON_RUNS].find({"_id": {"$regex": f"^{re.escape(args.prefix)}"}}, ["metrics"])
    for d in sorted(runs, key=lambda d: d["_id"]):
        if d["metrics"]:
            best[d["_id"]] = max(d["metrics"], key=lambda r: r["ap"])
    print_table(best)
    groups: dict[str, list[dict]] = {}
    for run, m in best.items():
        if "-s" in run:
            groups.setdefault(run.rsplit("-s", 1)[0], []).append(m)
    for name, ms in groups.items():
        if len(ms) > 1:
            print(
                f"{name} (n={len(ms)} seeds, mean ± sd): "
                + ", ".join(
                    f"{c.replace('@0.5', '')} {np.mean(v):.3f}±{np.std(v, ddof=1):.3f}"
                    for c in COLS
                    for v in [[m[c] for m in ms]]
                    if all(m.get(c) is not None for m in ms)
                )
            )


# ----------------------------------------------------------------------------------------- main


def main() -> None:
    """Runs the command line."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common_args(p):
        p.add_argument("--labels", nargs="+", default=DEFAULT_LABELS, help="label sets")
        p.add_argument("--device", default="auto")
        p.add_argument("--no-bf16", dest="bf16", action="store_false")
        p.add_argument("--limit", type=int, default=0, help="first N statements of train and dev")

    z = sub.add_parser("zeroshot", help="NLI baseline on dev, no training")
    common_args(z)
    z.add_argument("--name", default="zeroshot-nli")
    z.add_argument("--hypothesis", default=HYPOTHESIS)
    z.set_defaults(func=cmd_zeroshot)

    t = sub.add_parser("train", help="model A, one run per seed")
    common_args(t)
    t.add_argument("--name", default="A")
    t.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--accum", type=int, default=2)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--head-lr", type=float, default=1e-4)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--warmup", type=float, default=0.1)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--max-len", type=int, default=512)
    t.add_argument("--grad-checkpointing", action="store_true")
    t.add_argument("--no-save", dest="save", action="store_false")
    t.add_argument("--force", action="store_true")
    t.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="scores of a split into the statements (no text written)")
    p.add_argument("--run", required=True)
    p.add_argument("--split", required=True, choices=["train", "dev", "test"])
    p.add_argument("--device", default="auto")
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.set_defaults(func=cmd_predict)

    r = sub.add_parser("report", help="best epoch of each run, mean ± sd over seeds")
    r.add_argument("--prefix", default="")
    r.set_defaults(func=cmd_report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
