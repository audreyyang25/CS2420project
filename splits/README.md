# Conversation-level splits

One file per benchmark, `<benchmark>.json`, holding the `conv_id` lists for a fixed 60/20/20
train/dev/test split. These are **committed** -- they are the one source of truth for which
conversation is in which split, which is why `TurnRecord` has no `split` field.

    {"benchmark": "bfcl_v4_mt", "seed": 0, "created_utc": "...", "git_sha": "...",
     "train": ["bfcl_mt_0001", ...], "dev": [...], "test": [...]}

Rules:
- Split by conversation, never by turn: no conversation may contribute turns to two splits.
- Fix and commit these lists on **2026-11-10**, then do not change them. If a later change is
  unavoidable, commit it as its own commit that says why, and re-run everything downstream.
- Generated from `configs/splits.yaml` at the pinned seed.
