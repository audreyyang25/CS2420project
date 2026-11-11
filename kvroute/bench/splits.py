"""Conversation-level train/dev/test splits: build them once, then read them everywhere.

Why this lives in bench/ and not in each adapter: split filtering done three times is split
filtering done three slightly different ways, and a predictor tested on turns from a conversation
it trained on measures nothing. `load_benchmark` applies the filter centrally, so an adapter only
has to return conversations.

WHAT CAN AND CANNOT BE BALANCED
-------------------------------
A split assigns whole *conversations*, so only conversation-level properties are stratifiable:

  * benchmark   -- one file per benchmark, so 60/20/20 holds within each. Automatic.
  * task_type   -- a conversation's task family. Stratified.
  * depth       -- how many turns it has, bucketed. Stratified.

Two things people reasonably ask to balance are NOT split dimensions, and trying to make them
ones would break the split:

  * rollout (`src` / `tgt`, which model generated the history) -- every conversation is run under
    BOTH rollouts. They are two measurements of one conversation, so they must land in the same
    split; separating them puts the same conversation in train and test. Balanced by construction.
  * condition (the handoff: cold / translated / text / hybrid_N / warm / resume_N) -- every
    condition is run at every turn of every conversation, so each split already contains every
    condition in the same proportion. Also balanced by construction.

So the guarantee is: split by conv_id, keep everything about a conversation together, and
rollouts and handoffs balance themselves. What needs active work is task_type and depth.
"""
from __future__ import annotations

import json
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from kvroute.bench.base import Benchmark, Conversation
from kvroute.schema import SPLITS

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SPLITS_DIR = REPO / "splits"

DEPTH_BUCKETS: tuple[tuple[int, str], ...] = (
    (3, "2-3"),       # a handoff needs >= 2 turns; turn 0 is always cold
    (7, "4-7"),
    (15, "8-15"),
    (10**9, "16+"),
)


def depth_bucket(n_turns: int) -> str:
    """Turn count, bucketed. Exact counts make strata of size 1, which cannot be split 60/20/20."""
    for upper, label in DEPTH_BUCKETS:
        if n_turns <= upper:
            return label
    return DEPTH_BUCKETS[-1][1]


def stratum_of(conv: Conversation, stratify_by: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for key in stratify_by:
        if key == "depth":
            out.append(depth_bucket(conv.n_turns))
        elif key == "task_type":
            out.append(conv.task_type)
        else:
            out.append(str(conv.meta.get(key, "?")))
    return tuple(out)


def _order_key(conv_id: str, seed: int) -> int:
    """Stable across processes and machines: zlib.crc32, never the salted builtin hash()."""
    return zlib.crc32(f"{seed}:{conv_id}".encode())


def _largest_remainder(n: int, fractions: dict[str, float]) -> dict[str, int]:
    """Exact integer counts summing to n. Floor, then hand out what is left by largest remainder,
    ties going to the order in `fractions` (train first), so a stratum of 1 lands in train."""
    ideal = {k: n * v for k, v in fractions.items()}
    counts = {k: int(v) for k, v in ideal.items()}
    left = n - sum(counts.values())
    order = sorted(fractions, key=lambda k: (-(ideal[k] - counts[k]), list(fractions).index(k)))
    for k in order[:left]:
        counts[k] += 1
    return counts


def make_splits(convs: Iterable[Conversation], fractions: dict[str, float], seed: int = 0,
                stratify_by: Sequence[str] = ("task_type", "depth")) -> dict[str, list[str]]:
    """Assign whole conversations to splits, stratified, deterministically.

    Within each stratum the conversations are ordered by crc32(seed:conv_id) and sliced by the
    requested fractions, so the result depends only on the conv_ids and the seed -- never on the
    order the adapter happened to yield them in.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {fractions} = {sum(fractions.values())}")
    for name in fractions:
        if name not in SPLITS:
            raise ValueError(f"unknown split {name!r}; expected one of {SPLITS}")

    strata: dict[tuple[str, ...], list[Conversation]] = defaultdict(list)
    for c in convs:
        strata[stratum_of(c, stratify_by)].append(c)

    out: dict[str, list[str]] = {s: [] for s in fractions}
    for _, group in sorted(strata.items()):
        ids = sorted((c.conv_id for c in group), key=lambda i: (_order_key(i, seed), i))
        counts = _largest_remainder(len(ids), fractions)
        at = 0
        for name in fractions:
            out[name].extend(ids[at:at + counts[name]])
            at += counts[name]
    return {k: sorted(v) for k, v in out.items()}


def split_report(convs: Sequence[Conversation], splits: dict[str, list[str]],
                 stratify_by: Sequence[str] = ("task_type", "depth")) -> str:
    """Human-readable check that the split is actually balanced, printed before committing."""
    by_id = {c.conv_id: c for c in convs}
    where = {cid: s for s, ids in splits.items() for cid in ids}
    rows: list[str] = []
    rows.append(f"{'stratum':34s} {'n':>5s} " + " ".join(f"{s:>7s}" for s in splits))
    totals: dict[str, int] = dict.fromkeys(splits, 0)
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for c in convs:
        strata[stratum_of(c, stratify_by)].append(c.conv_id)
    for key, ids in sorted(strata.items()):
        counts = {s: sum(1 for i in ids if where.get(i) == s) for s in splits}
        for s in splits:
            totals[s] += counts[s]
        flag = "  <- too small to split" if len(ids) < len(splits) else ""
        rows.append(f"{'/'.join(key):34s} {len(ids):5d} "
                    + " ".join(f"{counts[s]:7d}" for s in splits) + flag)
    n = len(convs)
    rows.append(f"{'TOTAL':34s} {n:5d} " + " ".join(f"{totals[s]:7d}" for s in splits))
    rows.append(f"{'':34s} {'':5s} "
                + " ".join(f"{(totals[s] / n if n else 0):6.1%} " for s in splits))
    # depth and turn mass, which conversation counts alone can hide
    turns = {s: sum(by_id[i].n_turns for i in ids if i in by_id) for s, ids in splits.items()}
    tt = sum(turns.values())
    rows.append(f"{'turns (not conversations)':34s} {tt:5d} "
                + " ".join(f"{turns[s]:7d}" for s in splits))
    rows.append(f"{'':34s} {'':5s} "
                + " ".join(f"{(turns[s] / tt if tt else 0):6.1%} " for s in splits))
    return "\n".join(rows)


# ------------------------------------------------------------------------------------ reading

def split_path(benchmark: str, splits_dir: Path | str | None = None) -> Path:
    return Path(splits_dir or DEFAULT_SPLITS_DIR) / f"{benchmark}.json"


def load_split(benchmark: str, split: str, splits_dir: Path | str | None = None) -> set[str] | None:
    """conv_ids of one split, or None when the benchmark has no committed file yet.

    None means "not split yet", which callers must treat as "use everything" rather than "empty":
    a silently empty benchmark is the failure mode this whole module exists to avoid.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    p = split_path(benchmark, splits_dir)
    if not p.exists():
        return None
    obj = json.loads(p.read_text(encoding="utf-8"))
    if split not in obj:
        raise KeyError(f"{p}: no {split!r} key; has {sorted(k for k in obj if k in SPLITS)}")
    return set(obj[split])


def filter_to_split(bench: Benchmark, split: str | None,
                    splits_dir: Path | str | None = None) -> Benchmark:
    """Keep only the conversations in `split`. A no-op when split is None or no file exists,
    and idempotent, so it is safe to apply on top of an adapter that already filtered."""
    if split is None:
        return bench
    ids = load_split(bench.name, split, splits_dir)
    if ids is None:
        return bench
    return Benchmark(bench.name, [c for c in bench if c.conv_id in ids], bench.scorer)


# ------------------------------------------------------------------------------------ writing

def write_splits(benchmark: str, splits: dict[str, list[str]], seed: int,
                 stratify_by: Sequence[str], splits_dir: Path | str | None = None,
                 n_conversations: int | None = None) -> Path:
    from kvroute.provenance import git_sha

    p = split_path(benchmark, splits_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    obj = {
        "benchmark": benchmark,
        "seed": seed,
        "stratify_by": list(stratify_by),
        "n_conversations": n_conversations if n_conversations is not None
        else sum(len(v) for v in splits.values()),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        **{s: splits.get(s, []) for s in SPLITS},
    }
    p.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> int:
    import argparse
    import logging

    from kvroute.bench.base import load_benchmark
    from kvroute.config import load_config

    ap = argparse.ArgumentParser(description="Fix the conversation-level splits. Run ONCE.")
    ap.add_argument("--config", default="splits")
    ap.add_argument("--benchmarks", default=None, help="comma-separated; default: the config's")
    ap.add_argument("--jsonl", default=None, help="score a local JSONL instead of a benchmark")
    ap.add_argument("--splits-dir", default=None)
    ap.add_argument("--write", action="store_true",
                    help="actually write splits/<benchmark>.json; otherwise print the report only")
    ap.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    fractions = dict(cfg["fractions"])
    stratify_by = list(cfg.get("stratify_by", ["task_type", "depth"]))
    seed = int(cfg["seed"])
    names = ([b.strip() for b in args.benchmarks.split(",")] if args.benchmarks
             else list(cfg["benchmarks"]))
    if args.jsonl:
        names = ["jsonl"]

    rc = 0
    for name in names:
        kw = {"path": args.jsonl} if args.jsonl else {}
        bench = load_benchmark(name, split=None, **kw)
        convs = list(bench)
        if not convs:
            logging.error("[%s] no conversations; nothing to split", name)
            rc = 1
            continue
        splits = make_splits(convs, fractions, seed=seed, stratify_by=stratify_by)
        print(f"\n=== {name}  (seed {seed}, stratified by {'+'.join(stratify_by)}) ===")
        print(split_report(convs, splits, stratify_by))

        dest = split_path(name, args.splits_dir)
        if not args.write:
            print(f"[dry run] would write {dest} -- pass --write to commit it")
            continue
        if dest.exists() and not args.force:
            logging.error("[%s] %s already exists. These are meant to be fixed once; "
                          "pass --force only with a commit explaining why.", name, dest)
            rc = 1
            continue
        write_splits(name, splits, seed, stratify_by, args.splits_dir, len(convs))
        print(f"wrote {dest}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
