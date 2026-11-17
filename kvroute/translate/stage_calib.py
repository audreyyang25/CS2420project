"""Stage UltraChat as CHAT-FORMAT calibration and held-out files. Needs internet; run it once.

    HF_HUB_OFFLINE=0 python -m kvroute.translate.stage_calib

Writes, under kvroute/data/calib/:

  ultrachat_train_sft_chat.jsonl   calibration for translate.fit (--texts-jsonl)
  ultrachat_test_sft_chat.jsonl    held-out texts for tests/test_ridge_sanity.py

One {"messages": [...], "kind": ...} per line, so `ModelPair.encode` renders them with the target's
chat template and the fit sees the special tokens labelling histories are full of. The plain-text
files stage_models.sh wrote before 2026-11-17 joined message contents with newlines; a translator
fitted on them never saw <|start_header_id|>, <|end_header_id|> or <|eot_id|>, translated them at
relative KV error ~1.0, and scored CoQA KL ~1.0 (see `translate.diagnose`). They are left in place
so that fit stays reproducible, under their old names.

Mixture as before, after KV-Lingo (arXiv 2609.32610): natural conversations plus conversations
concatenated into long multi-conversation chats. `fit --max-len` truncates every text, so on a
24 GB card the long half contributes multi-turn structure up to 2,048 tokens rather than long
positions.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

OUT_DIR = Path("kvroute/data/calib")
TRAIN = OUT_DIR / "ultrachat_train_sft_chat.jsonl"
HELDOUT = OUT_DIR / "ultrachat_test_sft_chat.jsonl"


def _clean(messages) -> list[dict]:
    """UltraChat rows alternate user/assistant; keep exactly the role and content keys."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def _chars(messages) -> int:
    return sum(len(m["content"]) for m in messages)


def write_train(rows, path: Path, n_natural: int, n_long: int, long_chars: tuple[int, int]) -> dict:
    lo, hi = long_chars
    counts = {"natural": 0, "concatenated": 0}
    with path.open("w", encoding="utf-8") as f:
        for _ in range(n_natural):
            f.write(json.dumps({"messages": _clean(next(rows)["messages"]), "kind": "natural"}) + "\n")
            counts["natural"] += 1
        for _ in range(n_long):
            msgs: list[dict] = []
            while _chars(msgs) < lo:
                msgs += _clean(next(rows)["messages"])
            # drop whole trailing turns past the budget, so no message is cut mid-way
            while len(msgs) > 2 and _chars(msgs) > hi:
                msgs = msgs[:-2]
            f.write(json.dumps({"messages": msgs, "kind": "concatenated"}) + "\n")
            counts["concatenated"] += 1
    return counts


def write_heldout(rows, path: Path, n: int) -> int:
    with path.open("w", encoding="utf-8") as f:
        for row in itertools.islice(rows, n):
            f.write(json.dumps({"messages": _clean(row["messages"]), "kind": "natural"}) + "\n")
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-natural", type=int, default=12000)
    ap.add_argument("--n-long", type=int, default=4000)
    ap.add_argument("--n-heldout", type=int, default=500)
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    args = ap.parse_args(argv)

    from datasets import load_dataset

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            TRAIN,
            "train_sft",
            lambda rows: write_train(rows, TRAIN, args.n_natural, args.n_long, (48_000, 64_000)),
        ),
        (HELDOUT, "test_sft", lambda rows: write_heldout(rows, HELDOUT, args.n_heldout)),
    ]
    for path, split, write in jobs:
        if path.exists() and path.stat().st_size and not args.force:
            print(f"[stage_calib] {path} already present (--force to rewrite)")
            continue
        rows = iter(load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True))
        print(f"[stage_calib] {split} -> {path}: {write(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
