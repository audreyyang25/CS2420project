# Runbook: first GPU runs of the live router

Written 2026-11-23 for the session driving the A40. Read it top to bottom before queueing anything.
Background is in RESULTS.md (*Router simulation at the 20-conversation checkpoint*) and in the
docstrings of `kvroute/route/policies.py` and `kvroute/route/live.py` (now `archive/router/code/route/`).

**State of the code:** `kvroute/route/live.py` passes its CPU tests on tiny models
(`tests/test_live.py`) and has **never run on a GPU or with a real tokenizer**. The point of this
runbook is to find out whether it works on real models before anyone trusts a number from it.
Stop at the first step that fails and report it; do not work around a failure by editing
`live.py` on the GPU host without saying so.

## 0. Rules for this run

- **Queue it behind whatever is running.** The live router times each handoff once, so anything
  else on the card contaminates its `ttft_ms`, and it would contaminate the other job's timings
  too. If it must share the card, say so in the report: quality fields stay valid, timings do not.
- **Do not write into `kvroute/data/records/`.** Live records go to `kvroute/data/live/` (the
  config's `out`), outside the `labels_*.jsonl` globs. Leave that as it is.
- **An A40 (48 GB) holds this**: 3B + 8B in bf16 is about 22.4 GiB, plus about 2 GiB per
  translator, plus caches. It is the 3B ↔ 8B pair only; nothing here touches the 70B.
- These runs are a **smoke test**. `--limit 2` means 2 conversations per benchmark. Do not launch
  the larger run in step 5 unless steps 1 to 4 pass.

## 1. Get the code

The work is one commit on the branch `timing-repeats` (message starts `route: MTRouter baselines`).

```sh
git fetch && git checkout timing-repeats && git pull      # if the host has git access
git log --oneline -1                                      # must show that commit
git status --short                                        # must be clean, or RunMeta says git_dirty
```

Without git on the host, commit first, then rsync from the Mac **including `.git`** (so `RunMeta.git_sha`
is real), excluding `kvroute/data`, `logs`, `*.egg-info` and `__pycache__`.

## 2. Check the prerequisites

```sh
# a) CPU tests on THIS environment (transformers 5 differs from the Mac's 4.x). About 3 minutes.
CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_live.py tests/test_route.py tests/test_schema.py -q

# b) label records with test-split turns must match the config's globs
ls kvroute/data/records/labels_primary*.jsonl kvroute/data/records_sharedgpu/labels_primary*.jsonl 2>/dev/null

# c) both translators
ls kvroute/data/translators/primary_ridge_k8/ridge.json kvroute/data/translators/primary_down_ridge_k8/ridge.json

# d) the benchmark data
ls kvroute/data/bench
```

What each one means if it is missing:

| missing | effect | what to do |
|---|---|---|
| (a) fails | the code does not work on this transformers version | stop, report the failure |
| (b) no records, or none from the test split | the run exits with `no test-split turns for these models` | stop; it needs the labelling pass first |
| (b) only `labels_primary`, no `labels_primary_down` | it runs, but the latency fit knows nothing about switching down, so `ours` decides that direction blind | fine for step 3, note it for step 4 |
| (c) one or both translators | it runs and logs a warning; `translated` / `hybrid_N` are not offered in that direction | fine for step 3, note it for step 4 |
| (d) | the run cannot load CoQA / QuAC | `bash stage_models.sh` stages them |

Not needed for these steps: Part B's `kvroute/data/predict/models.pkl` (without it the log says
`l-hat uses train base rates`), and the MTRouter checkpoint (only the `mtrouter*` policies use it).

## 3. Smoke test 1: `always_large`

It has the fewest dependencies and a known answer, so it tests the cache bookkeeping alone.

```sh
mkdir -p logs
python -m kvroute.route.live --config route_live --policy always_large --limit 2 \
    2>&1 | tee logs/live_always_large.log
```

Output: `kvroute/data/live/route_live.always_large.lam0.0001.mu0.01.jsonl` and a `.json` beside it
(`always_large` ignores lambda and mu; they are only in the file name).

**Pass criteria.** Check all four; this script prints what is needed:

```sh
python - <<'EOF'
import glob, json
for p in glob.glob("kvroute/data/live/route_live.always_large.*.jsonl"):
    for line in open(p):
        d = json.loads(line)
        if "_meta" in d:
            continue
        f = d["features"]
        print(d["benchmark"], d["conv_id"][:8], d["turn_idx"], d["tgt_model"], f"{d['condition']:12s}",
              f"H={int(f['history_tokens']):5d} prefill={d['prefill_tokens']:5d}",
              f"kl={d['kl_cold_vs_cond']} drop={d['score_drop']} ttft={d['ttft_ms']:.1f}ms")
EOF
```

1. Turn 0 of each conversation is `cold`. Every later turn is `warm` or `resume_N` with a **small
   N** (a handful of tokens: the chat template re-tokenising the previous answer), all on
   `llama-3.1-8b`.
2. `prefill` is far smaller than `H` on every turn after the first. If it is close to `H`, the
   cache is not being reused.
3. `kl` is at or below about **1e-3** on every turn after the first. That is the bf16 noise floor
   measured for `warm` (KL 1e-4 to 7e-4 against cold). A KL of 0.01 or more means the cache and the token ids have
   come apart.
4. `drop` (`score_drop`) is 0 on nearly every turn. A rare non-zero value is a near-tie flipping
   under bf16 rounding; a pattern of them is a bug.

Also record: whether N is constant across turns, and whether `ttft` for these turns is lower than
`cold`'s on a comparable history in the label records. (`warm` reading slower than `cold` is an
open anomaly in the label timings; a live reading is independent evidence either way.)

**If it fails.** A `RuntimeError` naming a negative KL means the teacher-forced positions are
misaligned. A chat-template error from `split_prompt` means prefix stability broke. An error from
`load_runners` means the model sharing between the two directions does not work with real
`ModelPair`s (the tests build pairs differently). Report the traceback and stop.

## 4. Smoke test 2: `ours`

Only if step 3 passed.

```sh
python -m kvroute.route.live --config route_live --policy ours --limit 2 \
    2>&1 | tee logs/live_ours.log
```

This one makes real decisions, so there is no single expected output. Report:

- the last log lines (`[live] {...}`): `mean_score`, `mean_ttft_ms`, `switch_rate`, `frac_large`,
  the `frac_<condition>` mix, `mean_decide_ms`, `mean_kl_vs_cold`, `mean_score_drop_vs_cold`;
- whether any `translated` / `hybrid_N` / `resume_N` handoffs were chosen at all. With
  `lam: 1e-4` and `mu: 0.01` it may simply stay on one model; that is a result, not a failure;
- for any turn after a `translated` or `hybrid_N` handoff: its `kl` and `drop`, and
  `features.cache_lossy_tokens`. Whether loss persists on the turns that follow a translated
  handoff is the thing the simulator cannot see.

If it never switches, rerun with a setting that forces the question, and say which you used:

```sh
python -m kvroute.route.live --config route_live --policy ours --mu 0.03 --limit 2
python -m kvroute.route.live --config route_live --policy always_translate --limit 2
```

## 5. The real run, only after 3 and 4 pass and only on a free card

The config's default is 20 conversations per benchmark on the test split. One file per
policy × lambda × mu; each run is resumable by rerunning the same command (it skips conversations
already finished).

```sh
for p in always_small always_large mtrouter_blind ours; do
    python -m kvroute.route.live --config route_live --policy $p 2>&1 | tee logs/live_$p.log
done
```

Notes for whoever reads the output:

- Timings are **single readings**, one handoff per turn, not the median of repeats that labels
  record. `ttft_ms` does not include the policy's decision time; that is `decide_ms` in the JSON.
- On a resumed run the `.json` summary covers only the conversations of that invocation. The
  `.jsonl` is complete; recompute the summary from it.
- `max_history_tokens` is in the config but the live router does not enforce it yet.
- The `mtrouter`, `mtrouter_q_blind` and `ours_mtq` policies need a trained checkpoint first:
  `python -m kvroute.route.mtrouter --config route_mtrouter`. That needs the `tgt` rollout of
  **both** directions on train, and `Qwen/Qwen3-Embedding-0.6B` in the HF cache, which
  `stage_models.sh` does not stage. Do not attempt it as part of this runbook.

## 6. What to report back

Append a dated section to this file (or paste it to the user) with:

1. the commit the host ran, and whether `git status` was clean;
2. the result of each check in step 2;
3. for step 3: the printed table and a pass/fail against each of the four criteria;
4. for step 4: the summary line and the three observations asked for;
5. whether the card was shared while it ran;
6. any traceback in full, and any file edited on the host.
