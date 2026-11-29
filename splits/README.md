# Conversation-level splits

One file per benchmark, `<benchmark>.json`, holding the `conv_id` lists for a fixed 60/20/20
train/dev/test split. These are **committed** -- they are the one source of truth for which
conversation is in which split, which is why `TurnRecord` has no `split` field.

    {"benchmark": "coqa", "seed": 0, "stratify_by": ["task_type", "depth"], "n_conversations": 7080,
     "created_utc": "...", "git_sha": "...",
     "train": ["coqa_1a2b3c4d5e6f", ...], "dev": [...], "test": [...]}

Rules:
- Split by conversation, never by turn: no conversation may contribute turns to two splits.
- The lists are fixed. If a change is truly unavoidable, it gets its own commit saying why, and
  everything downstream re-runs.
- Generated from `configs/splits.yaml` at the pinned seed:
  `python -m kvroute.bench.splits --benchmarks coqa,quac` prints the report, `--write` writes.
  Generate on the GPU machine (that is where the data is) and copy back **only the `.json`
  files** -- syncing the whole folder overwrites this README with the machine's stale copy.
- Stratified by `task_type` and conversation depth (2-3 / 4-7 / 8-15 / 16+ turns), so every split
  has the same mix. That balances the splits *against each other*; it does not balance depths
  *within* one. CoQA is ~94% conversations of 8+ turns, and counted in turns early turns (1-3) are
  rarer still -- report predict/ and route/ results per depth bucket, and reweight in predict/ if
  early turns matter.

## Status

| benchmark | file | conversations | train / dev / test | turns |
|---|---|---|---|---|
| `coqa` | `coqa.json` | 7,080 | 4,248 / 1,421 / 1,411 | 108,508 |
| `quac` | `quac.json` | 11,567 | 6,940 / 2,314 / 2,313 | 83,568 |
| `convfinqa` | `convfinqa.json` | 3,031 | 1,819 / 608 / 604 | 11,098 |
| `scienceworld` | -- | | | adapter not written |
| `tau2` | -- | | | adapter not written |

All three files are drawn from each dataset's own `train` portion; its `validation` (ConvFinQA:
`dev.json`) portion is left untouched as an extra held-out set.

## History

- **Late.** The plan fixed these lists on 2026-11-10; they were first generated on 2026-11-14,
  because no benchmark adapter existed before then. No turn record existed before them either,
  so nothing downstream was built on a different split.
- **CoQA regenerated once, before any labelling.** CoQA has no id column, so `conv_id` is a
  content hash. The first version hashed story + first question only, which collided on real data:
  8 ids were shared by two conversations each, one of them across dev and test (a leak), and the
  labeller -- which resumes by `conv_id` -- would have skipped the second conversation of each
  pair as already done. That first `coqa.json` (7,080 entries, 7,072 unique, `git_sha` d60a6c9)
  was committed in b53f790 and replaced in the next commit. The id now hashes the whole
  conversation; all 8 collisions turned out to be genuinely different conversations, so all 7,080
  are kept. Exact duplicate rows would be dropped, and `bench.base.load_benchmark` refuses
  duplicate ids from any adapter (`tests/test_conv_ids.py`). `quac.json` was unaffected: QuAC
  ships its own `dialogue_id`.
- Adding a file for a benchmark that has none (scienceworld, tau2) is not a change to the
  existing lists and needs no special commit.
- **ConvFinQA added 2026-11-28**, from the release's `train.json` (data.zip at commit `bd38f28`,
  sha256 pinned in `stage_models.sh`). 3,037 conversations, 6 single-turn ones dropped by the
  adapter (`min_turns=2`); ids are the release's own, made path-safe. Stratified by
  simple/hybrid x depth (2-3 / 4-7 / 8-15 turns). The file's `git_sha` (`1cce0bc`) is the commit
  the adapter was written **on top of**, before it was committed; the adapter and this file were
  committed together. The lists depend only on the ids and the seed, so rerunning
  `python -m kvroute.bench.splits --benchmarks convfinqa` reproduces them.
