# CS2420 — quality-aware per-turn LLM routing with KV cache transfer

Shared context for Claude Code. Four-person team writing a paper. Read this before touching
anything under `kvroute/`.

## Project

At each turn of a conversation a **router** chooses a **target model** and a **handoff**:

| Condition | What the target model gets |
|---|---|
| `warm` | **stay with the same model** (src → src): it already holds the whole history, so only this turn's prompt is prefilled |
| `cold` | it re-prefills the full history from tokens — **the quality reference**, maximum cost |
| `translated` | the source model's KV cache, mapped into the target's by a ridge translator (Heo et al. 2026) |
| `text` | a summary of the history, written by the source model, cold-prefilled |
| `hybrid_N` | translate the prefix, cold-prefill the last `N` tokens |
| `resume_N` | switch to a model that served an **earlier** turn: it still holds a valid cache prefix, so only the `N`-token gap since then is prefilled |

The research question is **quality-aware** routing: predicting *per turn*, before committing,
whether a cheap handoff will hold quality. `cold` and `warm` bracket the problem — `cold` bounds
quality from above at maximum cost, `warm` bounds cost from below.

`resume_N` is **lossless**: a prefix cache is exactly correct in a causal model (a token's KV
depends only on tokens before it), so resuming gives cold's distribution at a fraction of the cost,
and `warm` is its `N = 0` case. It is therefore a **cost** condition, not a quality one — what the
router needs to know is whether that cache is still *resident*, which is a serving-system
assumption to state explicitly, not a model property. Measured on the `tgt` rollout by truncating
the target's own cache to `H − N`: the gap's *content* does not change the cost, so this gives the
exact cost without needing a genuinely interleaved trajectory.

**Routing is bidirectional.** The router must know when to switch *down*, not only when to
escalate. `MODEL_PAIRS` carries `primary_down` / `secondary_down`, and the ridge is directional, so
each needs its own fit (`translate_fit_primary_down.yaml`). A downgrade should actually fit more
easily — 32 layers × 1024 of source compresses into 16 × 512 of target, so there is more input
information than output dimensions. `MODEL_RANK` gives each slug a capability tier and
`TurnRecord.direction` reads `up` / `down` / `same` off it.

### Model pairs

Defined in `kvroute.schema.MODEL_PAIRS`.

- **primary** — `llama-3.2-1b` → `llama-3.1-8b`. Cheap; used for all experiments.
- **secondary** — `llama-3.1-8b` → `llama-3-70b`. The headline latency story; fewer conversations.
- **secondary_fallback** — `llama-3.1-8b` → `llama-3.1-70b`.

**The primary pair is not matched-KV.** `llama-3.2-1b` has `head_dim` 64, `llama-3.1-8b` has 128
(both have 8 KV heads). Heo et al. only validate matched-KV pairs, and Exp 3a used
`llama-3.2-3b -> llama-3.1-8b`, which *is* matched. Consequences, in full in
`translate/pair.py::MATCHED_KV_NOTE`:

- no head-to-head map exists, so each target head is regressed on the **full** source width. The
  code does this for every pair, so both pairs are fitted by identical math.
- **the Exp 3a quality numbers do not transfer to this pair.** Re-establish them before trusting
  the 15%-of-cold sanity threshold here.
- `llama-3.2-3b -> llama-3.1-8b` stays available as the matched-KV control (`MODEL_PAIRS`
  accepts `'src->tgt'` too). Prefer it for anything that must be comparable with Exp 3a or the
  paper.

**Llama 3 and Llama 3.1 differ in tokenizer and in RoPE scaling.** The secondary pair crosses that
boundary, so check it first when its ridge maps look wrong. If they cannot be made to work, fall
back to `secondary_fallback` and say so explicitly in the paper. RoPE differences are handled
*exactly*, not approximately: keys are un-rotated with the source's own rotary module and
re-rotated with the target's. Tokenizer differences are not survivable at all, so
`ModelPair.assert_same_tokens` re-tokenizes every calibration text with both tokenizers and raises
on the first disagreement. The 70B runs as `RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8` — **FP8, and
that must be flagged wherever its numbers appear.**

### Benchmarks

`bfcl_v4_mt` (multi-turn function calling), `tau2`, `mrcr`. One adapter each in `kvroute/bench/`.

## Turn record

One JSONL line per **conversation × turn × condition**. Everyone reads and writes this. The
pydantic model is `kvroute/schema.py::TurnRecord`; it is the single source of truth and it
validates — do not hand-build these dicts.

```json
{
  "conv_id": "bfcl_mt_0042", "benchmark": "bfcl_v4_mt", "turn_idx": 3,
  "task_type": "function_call", "history_tokens": 4180,
  "src_model": "llama-3.2-1b", "tgt_model": "llama-3.1-8b",
  "condition": "translated", "translator": "ridge_k8",
  "ttft_ms": 41.2, "prefill_ms": 38.0, "translate_ms": 3.2,
  "output": "...", "task_score": 1.0,
  "kl_cold_vs_cond": 0.012, "nll_ref": 1.07,
  "probe": {"rel_l2_64": 0.21, "cos_64": 0.93},
  "seed": 0, "git_sha": "abc123"
}
```

Field notes:

- `condition` — `warm` | `cold` | `translated` | `text` | `hybrid_N`. `N` lives in the string
  (`hybrid_64`) and is read back via the `.hybrid_n` property. `.is_translating` is true for
  `translated` and every `hybrid_N`.
- `src_model` / `tgt_model` — **slugs**, not HF ids; the mapping is `schema.MODEL_SLUGS`. An
  unregistered slug is a validation error, so typos cannot reach the data.
- `translator` — e.g. `ridge_k8`. Set iff the condition translates.
- `rollout` — **which model generated the assistant turns of the history**. `src` is the
  escalation trajectory (`cold`/`translated`/`text`/`hybrid_N` live here); `tgt` is the target's
  own trajectory, the only one where `warm` exists and where the `always_large` baseline comes
  from. Part of `key`, so the two passes never collide on resume. `ROLLOUT_CONDITIONS` in
  `labels/run.py` says which conditions are defined on each.
- timings are **milliseconds**, all non-negative. `prefill_ms` counts whatever was **not** already
  cached and so always includes this turn's prompt — `warm`'s saving is the history, not the
  prompt, so its `prefill_ms` is small but non-zero. `prefill_tokens` records how many tokens that
  covered, so route/ can model cost in tokens rather than in milliseconds measured on one GPU.
- `probe` — cheap cache-geometry signals over the last 64 positions (`rel_l2_64`, `cos_64`):
  translated vs. true KV. These are predictor *inputs*, not quality measurements.
- `features` — any other per-turn predictor inputs. **Must be computable before the router
  commits to a condition.** A post-hoc quality signal in `features` or `probe` is a leak, not a
  strong feature.
- `score_drop` — `reference_score − task_score(this)`. Absolute scores are never normalised across
  benchmarks — one point of bfcl and one of mrcr are not the same thing — so the label is built
  from *degradation against a same-turn reference*, which is unit-free by construction and cancels
  turn difficulty exactly.
- `score_reference` — **which** reference, because escalating and downgrading need different ones.
  Escalating, `'cold'`: cold on the target is both the handoff reference and the quality ceiling.
  Downgrading, the **stronger model's slug**: those two come apart, and scoring a downgrade against
  the small model's own cold answer would call it safe whenever the translation was merely faithful
  to a worse answer. One consequence to expect: on a downgrade, `cold`'s own `score_drop` is
  **not** zero — it is the pure capability cost of being on the smaller model, cleanly separated
  from any handoff loss. `kl_cold_vs_cond` always references the condition's own target, in both
  directions.
- `is_safe` — derived label: this handoff did not cost us the turn. Written by `labels/` from the
  config's `safety:` block (`labels/safety.py`), predicted by `predict/`. `None` until labelled.
- `label_rule` — **how** `is_safe` was derived, e.g. `score_drop<=0.0 and kl<=0.05`, or
  `kl<=0.05 (no task_score)` when the benchmark scored nothing. Always set together with
  `is_safe`, so a row's label is never ambiguous and `predict/` can filter on the rule it trusts.
- `seed`, `git_sha` — per line, so records stay traceable after runs are concatenated.

Rules the model enforces (see `tests/test_schema.py`, which is the executable form of this list):

- unknown fields are rejected — a typo fails loudly instead of vanishing
- `warm` and every `resume_N` require `src_model == tgt_model` — the target continues from its
  **own** cache (`reuses_own_cache`)
- `warm`, `resume_N` and `cold` run no translator (`translate_ms == 0`, `translator is None`)
- translating conditions require both a `src_model` and a `translator`, and `src_model != tgt_model`
  (translating a cache into its own model is the identity — that is `warm`)
- `cold` is the reference, so its own `kl_cold_vs_cond` must be `0.0` or `None`, and so must its
  `score_drop` **when** `score_reference` is `'cold'` (see above for why a downgrade differs)
- `is_safe` and `label_rule` are set together or both `None`; a `score_drop` needs a
  `score_reference`
- `turn_idx == 0` must be `cold` with `history_tokens == 0` — there is no history to hand off

There is deliberately **no `split` field**: see below.

## Translation (`translate/`)

`ridge.py` holds the translator. `fit()` collects paired per-head K and V from both models **on the
same tokens** and solves a centered ridge per target layer; `apply(src_cache)` returns a
target-shaped HF `DynamicCache`; `save`/`load` use safetensors plus a JSON sidecar.

**Per layer and per head.** The solve runs once per target layer over all its target heads. That is
not an approximation — in a multi-output ridge the output columns are independent, so the columns
of `W` for head `h` *are* the per-head closed-form solution, and sharing one Gram factorisation
across a layer's heads is what makes an 80-layer target affordable. `head_map(lt, h, kind)` returns
that per-head map; `fit_r2[kind][lt][h]` is its per-head R².

**Two fit modes**, because the 70B does not fit beside its own statistics:

| mode | what is resident | use |
|---|---|---|
| `memory` | both models + moments | 1b → 8b |
| `sharded` | one model at a time; moments accumulated against on-disk shards; the ridge solved with no model loaded | 8b → 70b |

`estimate_fit_memory()` prints the budget *before* anything large is loaded, so an over-budget fit
fails in seconds instead of OOMing an hour in. Run `--estimate-only` to just see the numbers.
Calibration subsamples tokens at `stride=4` and excludes BOS; position 0 of a translated cache uses
the target's own BOS KV, which is a constant and so costs nothing at switch time.

`apply()` is timed end to end (CUDA synchronised) and leaves the result in `last_translate_ms` —
that is the number `TurnRecord.translate_ms` records.

## Labelling (`labels/`)

`run.py` rolls the **source** model forward turn by turn so the history a handoff carries is the
history the source actually produced, then answers each turn t ≥ 1 with the target under every
condition. `ttft_ms` is the wall time from "the turn arrives" to "the first response token exists",
so it includes translation or summarisation, the prefill and the first decode step;
`translate_ms` and `prefill_ms` are its components (`translate_ms` carries the summariser's time
for `text`). `kl_cold_vs_cond` is the mean per-token KL(p_cold ‖ p_cond) over the first 64 tokens
of the **cold** response, teacher-forced, so every condition is judged on one token sequence.

It is resumable (records already on disk are skipped; `cold` is still recomputed when another
condition at that turn needs the KL reference), shardable with `--shard i/n` into one JSONL per
shard, and `--dry-run` does 5 conversations with short decodes into a `.dryrun` file.

**`is_safe` is derived, not guessed** (`labels/safety.py`). `score_drop ≤ ε AND kl ≤ κ`, with ε
per benchmark since the scales differ. On a binary-scored benchmark `score_drop ∈ {−1,0,1}`, so it
carries little gradation and KL is the continuous surrogate — which is exactly the relationship
T1 measures. When a benchmark scored nothing the rule falls back to KL alone and `label_rule` says
so, so the two label definitions are never silently mixed. `predict/` can classify `is_safe` *and*
regress `score_drop` from the same record; predicting the **absolute** score is the one option to
avoid, since it mixes turn difficulty (which the router cannot control, and which dominates the
variance) with handoff loss (which it can).

**Two rollout passes**, because the conditions are not all defined on the same trajectory
(`ROLLOUT_CONDITIONS` in `labels/run.py`):

| rollout | conditions | why |
|---|---|---|
| `src` | cold, translated, text, hybrid_N | the target has nothing cached, so it must be handed the history |
| `tgt` | cold, **warm**, **resume_N** | the target generated its own history, so it has a cache to reuse; translating from it into itself is the identity |

Run `--rollout src` and `--rollout tgt`; they write separate files
(`labels_primary.src.jsonl`, `labels_primary.tgt.jsonl`, both caught by the `labels_primary*.jsonl`
globs). The target pass is what produces real `warm` numbers and the always-large baseline, and
comparing `cold` at the same turn across the two bounds the simulator's path-dependence — route/
replays per-turn records as if a turn's cost and quality were independent of how earlier turns were
routed, which is an assumption, not a fact.

Observed and worth knowing: `warm`'s KL to cold comes out at about `−1e−9`. That is float error, and
it is the expected result — a prefix cache is numerically identical to a fresh prefill, so warm
loses nothing. `_clamp_kl` zeroes anything inside `1e-5` and raises beyond it, because a genuinely
negative KL means the teacher-forced positions are misaligned.

`validate.py` is **exhibit T1**: Spearman ρ between KL and the task-score drop, per benchmark and
condition, with a permutation p-value. If KL does not track the score drop, KL is the wrong label
and predict/ needs a different one — that is a finding, not a failure.

`validate.py` groups by `condition@rollout`, so a condition is only ever judged against the cold
record of its own trajectory.

## Conventions

**Split by conversation, never by turn.** A conversation's turns are correlated; a predictor tested
on turns from a conversation it trained on is measuring nothing. 60/20/20 `train`/`dev`/`test`
per benchmark. The `conv_id` lists live in `splits/<benchmark>.json` and are **committed** — one
source of truth, which is why `TurnRecord` has no `split` field. Cross-validation inside `train`
groups by `conv_id` too. **Fix and commit the lists on 2026-11-10, then leave them alone**; if a
later change is truly unavoidable, it gets its own commit saying why, and everything downstream
re-runs.

**Seeds are fixed.** The master seed is pinned in `configs/base.yaml` (`seed: 0`); every RNG
derives from it. It goes in each `TurnRecord` and each `RunMeta`.

**Every output file records its git sha and its config.** First JSONL line, or the `meta` key of a
JSON sidecar beside a CSV or PNG, as a `schema.RunMeta`: `git_sha`, `git_dirty`, `config_name`,
`config_sha256` (of the *resolved* config, after `base.yaml` is merged), `seed`, `created_utc`,
`kvroute_version`, and `host`/`gpu` for GPU runs. A number whose `RunMeta` says `git_dirty: true`
is not a result yet — flag it or re-run it clean.

**One YAML per experiment** in `configs/`, each starting from `base.yaml` via `defaults: base`, and
each declaring where it writes (`out:`). No parameters in argv that belong in a config.

**`labels/` is the only stage that measures quality.** Everything downstream reads its JSONL and
never re-measures. `route/`'s simulator replays records, so comparing policies costs no GPU time.

**`figures/` reads records and nothing else** — never a model, never the GPU, never a hand-edited
number. Each figure writes its source data next to the PNG.

## Layout

```
kvroute/
  schema.py     TurnRecord + RunMeta
  config.py     `defaults: base` merge, {interpolation}, config_sha256
  provenance.py git sha / RunMeta / the JSONL reader+writer every stage uses
  translate/    A: pair.py (loading + compat checks), ridge.py (fit/apply/save/load),
                   shards.py (activations to disk), fit.py (CLI)
  labels/       A: run.py (conditions -> turn records), safety.py (the is_safe rule),
                   validate.py (exhibit T1)
  predict/      B: features, probes, models                      -- stub
  route/        C: objective, policies, simulator, live runner    -- stub
  bench/        D: base.py (the Conversation/Scorer contract + a jsonl adapter);
                   bfcl / tau2 / mrcr adapters                    -- stubs
  figures/      D: one script per paper figure                    -- stub
  data/         gitignored: turn records, shards, fitted translators
configs/        one YAML per experiment, all inheriting base.yaml
splits/         committed conv_id lists, one file per benchmark
tests/          CPU tests on tiny Llamas; GPU tests marked `gpu`
tests/fixtures/ dryrun_conversations.jsonl, for --dry-run and the CPU tests
preliminary_experiments/   the three pre-proposal experiments (exp1 TTFT, exp2 traces,
                           exp3 KV translate) + their RESULTS.md. Frozen; not linted.
third_party_kvtransfer/    vendored, commit 0d39a44. RoPE and HF cache plumbing only.
```

`predict/`, `route/`, `figures/` and the three real bench adapters are **stubs**; their docstrings
state scope and owner. Fill them in, don't reorganise them. An unimplemented bench adapter raises
`NotImplementedError` naming its owner rather than returning an empty list, so it can never be
mistaken for "no data".

## Running things

```sh
make test      # pytest; GPU tests are marked `gpu` and skipped locally
make lint      # ruff check + format check
make fmt       # ruff autofix + format
make figures   # regenerate every figure from kvroute/data (fails until figures/ exists)
```

```sh
# fit a translator (add --estimate-only to just see the memory budget)
python -m kvroute.translate.fit --config translate_fit_primary
python -m kvroute.translate.fit --config translate_fit_secondary    # sharded, for the 70B

# ground truth, then exhibit T1
python -m kvroute.labels.run --config labels_primary --dry-run \
    --jsonl tests/fixtures/dryrun_conversations.jsonl
python -m kvroute.labels.run --config labels_primary --rollout src --shard 0/4
python -m kvroute.labels.run --config labels_primary --rollout tgt --shard 0/4   # warm/resume

# switching down: its own translator, and score_drop referenced to the stronger model
python -m kvroute.translate.fit --config translate_fit_primary_down
python -m kvroute.labels.run --config labels_primary_down --rollout src
python -m kvroute.labels.validate 'kvroute/data/records/labels_primary*.jsonl' --out /tmp/T1
```

Tests are plain `pytest` — `python3 -m pytest tests/test_schema.py -k hybrid` to narrow. They must
pass on a GPU-less laptop: anything needing CUDA is `@pytest.mark.gpu`, anything slow is
`@pytest.mark.slow`. The CPU tests build tiny randomly-initialised Llamas, including a
deliberately mismatched-KV pair, so the ridge mathematics and the cache plumbing are exercised for
real without a download. The Exp 3a reproduction is `tests/test_ridge_sanity.py`, marked `gpu`:

```sh
pytest tests/test_ridge_sanity.py -m gpu -s        # 3b -> 8b control by default
KVROUTE_SANITY_PAIR=primary pytest tests/test_ridge_sanity.py -m gpu -s
```

Local dev is an Apple Silicon Mac with no GPU (`pip install -e '.[dev]'`). GPU work runs on a
Runpod 1×H200 pod; `setup_pod.sh` provisions it and installs the `gpu` extra. Keep CPU-only code
importable without `torch`.
