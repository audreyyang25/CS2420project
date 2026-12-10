# Transferring KV Cache for Multi-Turn Model Routing: results

A dated log, oldest first. The paper's question is **which part of a translated cache to
recompute**; its current numbers are the last sections. Since 2026-12-05 the files of earlier work
live under `archive/` (`archive/README.md`), and every branch named below is merged into `main`
and kept as the tag `archive/<branch>`.

| sections | status | files |
|---|---|---|
| Experiments 1–3, benchmark shape, Heo et al. | preliminary (feasibility) | `archive/preliminary/` |
| Safety predictor, router simulation, ConvFinQA gap | router, set aside | `archive/router/` |
| Rebuilding part of a translated cache (2026-11-30) | **main** | `results/rebuild_2026-11-30.*`, `plots/f5_rebuild.*` |
| Evidence, BM25, offline rankers, selectors at 20%, one pass, attention, split budget (2026-12-01/02) | preliminary, superseded by all of dev | `archive/preliminary/results/` |
| Every deployable selector on the test split, at 5% and 20% (2026-12-03) | **main**; its RaReCache TTFTs overstate selection | `results/test05_*`, `results/test20_*` |
| Every selector on all of dev (2026-12-04) | **main** | `results/fulldev_2026-12-04.*` |
| The dev winners on all of test (2026-12-06) | **main**, the test result of record | `results/fulltest_2026-12-06.*` |
| Budget sweep (`RUNBOOK.md`) | **not run yet** | — |


Run 2026-10-27 on one NVIDIA H200 (143 GB, driver 595.91, Runpod secure cloud, pod `5bqtkhmlgrlub4`).
Software: torch 2.13.0+cu130, transformers 5.19.0, vLLM 0.32.0. Seed 0 everywhere. Every run's full config and
environment are in `archive/preliminary/results/*_config.json`; raw logs are in `archive/preliminary/results/logs/`.

| Experiment | Headline | Plot |
|---|---|---|
| 1. TTFT cost of switching | Escalating to 70B mid-conversation at a 32k-token history costs **6.57 s** TTFT, vs **0.08 s** if the 70B already had the history cached (**81×**). At 8k: 1.21 s vs 0.044 s (28×). | `archive/preliminary/plots/exp1_ttft_vs_length.png` |
| 2. Prefill caused by switching | With a simple escalation heuristic on BFCL tool-use traces, **28%** of estimated prefill latency is caused by switches (17% of prefill tokens). Random switching at p = 0.1–0.5 per turn: **47–70%** (BFCL), **23–43%** (ultrachat). Free transfer would remove all of it. | `archive/preliminary/plots/exp2_switch_fraction.png` |
| 3a. KV translation (3B → 8B) | Fully translated history keeps **88%** of the history's benefit (KL to cold 0.045 vs 0.39 with no history; top-1 agreement 93.9% vs 82.8%), and translating is **4.2–6.8× faster** than 8B prefill at 2k–8k tokens. | `archive/preliminary/plots/exp3_ppl_by_condition.png`, `archive/preliminary/plots/exp3_layer_r2.png` |
| 3b. Predicting when transfer is safe | Prediction mismatch varies **~6×** across conversations (KL p10 0.015 → p90 0.091 nats/token). A **64-token tail probe** identifies high-KL transfers with **AUROC 0.81** [0.75, 0.86]. When transferring 75% of conversations, it incurs **21% less KL than random selection**. Better answer accuracy and a latency benefit have not been established. | `archive/preliminary/plots/slide_findings/05_selective_transfer.png`, `archive/preliminary/plots/exp3b_loss_hist.png` |

## Figures for slides

These views use shorter labels to make the findings easier to present. Each figure is available as a PNG, editable SVG and PDF in `archive/preliminary/plots/slide_findings/`.
[Preview all five](archive/preliminary/plots/slide_findings/preview.png) · [Download all formats](archive/preliminary/plots/slide_findings/slide_figures.zip) · [Data sources and calculations](archive/preliminary/plots/slide_findings/figure_sources.json).

### Reusing a cache avoids seconds of waiting

With 32k history tokens, the 70B **FP8** model took **6.57 s** to start responding after a full reread, **0.64 s** when returning to a cache missing only the latest 2k tokens, and **0.08 s** with the history already cached. Measured on one H200 with vLLM, one request at a time; medians of six runs after warmup.

![Time to first token at 32k history tokens: 6.57 seconds for a full reread, 0.64 seconds with 2k tokens missing from the cache, and 0.08 seconds with the history cached](archive/preliminary/plots/slide_findings/01_cache_reuse_delay.png)

### Switching overhead depends on the workload

Under the simple escalation rule, switching caused **27.8%** of estimated prompt-processing time on BFCL and **2.1%** on UltraChat. These are **simulation results**, using the latency fit from Experiment 1. The percentages cover prompt processing, not total response time.

![Simulated share of prompt-processing time caused by switching: 27.8 percent on BFCL and 2.1 percent on UltraChat](archive/preliminary/plots/slide_findings/02_switching_overhead.png)

### Translation saves more time as history grows

For 3B → 8B, translating an 8k-token history took **37 ms**, versus **254 ms** to reread it (**6.8×** faster). At 512 tokens the advantage was only **1.4×**. These measurements cover history processing in Hugging Face Transformers and assume the source cache already exists; they are not full-router speedups.

![History-processing time for translation and a full reread from 512 to 8k tokens, showing speedups growing from 1.4 times to 6.8 times](archive/preliminary/plots/slide_findings/03_translation_time.png)

### QA scores stayed close on CoQA, fell more on QuAC

In the preliminary A40 snapshot, translated-cache F1 was **0.685 vs 0.702** for a full reread on CoQA and **0.308 vs 0.355** on QuAC. The plot shows F1 on a 0–100 scale. Each benchmark pools 40 train and test conversations, so this is **a progress snapshot, not a held-out test result**. The plot uses the documented summary in the comparison section below; the underlying A40 snapshot is absent from this checkout and no confidence intervals are available. The target retains the shared instruction prefix.

![Preliminary A40 answer F1: full reread versus translated cache, 70.2 versus 68.5 on CoQA and 35.5 versus 30.8 on QuAC](archive/preliminary/plots/slide_findings/04_qa_scores_snapshot.png)

### A 64-token check reduced prediction mismatch

In the original 300-conversation UltraChat experiment, both strategies transfer 225 conversations and fully reread the other 75. Mean KL over all 300 conversations is **0.0248 with the check vs 0.0315 with random selection**, a **21% reduction**. The reread conversations contribute zero KL. Here KL measures **prediction mismatch, not answer accuracy**; this result does not show that the check prevents worse answers. The check still leaves about 55% of the KL incurred by transferring every conversation, compared with 69% for random selection. Random selection uses one fixed seed. This is the Experiment 3b tail check, separate from the main pipeline's `oracle_probe`, which needs a full target-history cache.

The original time-saving panel has been removed: its cost model omitted translation work on conversations rejected after the check, even though the check needs a translated prefix. A latency benefit requires complete cost accounting or an end-to-end measurement.

![At the same 75 percent transfer rate, mean KL is 0.0315 for random selection and 0.0248 for a 64-token check; lower is better and answer-quality gains are untested](archive/preliminary/plots/slide_findings/05_selective_transfer.png)

---

## Experiment 1: TTFT cost of model switching

**What was run.** Two vLLM servers, one at a time, with prefix caching on. Small: `meta-llama/Llama-3.1-8B-Instruct` (bf16). Large: `RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8` (**FP8**, since 70B in bf16 does not fit on one H200). Settings: `max_model_len` 34816, `gpu_memory_utilization` 0.90, chunked prefill at vLLM's default of 8192 tokens per step.

Histories are real ultrachat_200k test conversations, concatenated through the chat template and truncated to 1k–32k tokens. Each request adds a ~100-token new user turn and asks for one token (`max_tokens=1`), streamed, with TTFT timed on the client. Cold runs start with a unique 16-token random prefix right after BOS so the prefix cache cannot match. There were 7 reps per point; the first was discarded, and the tables report the median and p90 of the other 6.

**Sanity checks passed.** vLLM's `cached_tokens` is 0 on every cold run. On warm and switchback runs it equals exactly the prefix the scenario leaves cached, rounded down to vLLM's 16-token cache blocks. Repeat runs agree within about 1%.

| history (tokens) | 1k | 2k | 4k | 8k | 16k | 32k |
|---|---|---|---|---|---|---|
| 70B cold (escalation) | 0.170 | 0.311 | 0.601 | 1.210 | 2.698 | 6.566 |
| 70B warm (cached) | 0.032 | 0.035 | 0.040 | 0.044 | 0.059 | 0.082 |
| 70B switchback, missed 2k / 8k | | | 0.337 / – | 0.381 / – | 0.469 / 1.524 | 0.640 / 2.146 |
| 8B cold | 0.028 | 0.051 | 0.104 | 0.222 | 0.503 | 1.237 |
| 8B warm (cached) | 0.010 | 0.011 | 0.013 | 0.017 | 0.025 | 0.040 |

Values are median TTFT in seconds; full table with p90 in `archive/preliminary/results/exp1_ttft_summary.csv`.

![TTFT against history length for cold, switchback and warm, on the 70B and the 8B](archive/preliminary/plots/table_exp1_ttft.png)

- Prefill throughput is 6.7–7.0k tokens/s for the 70B, falling to 5.0k at 32k. The 8B does 40k tokens/s, falling to 26.6k at 32k.
- A switchback costs roughly the missed segment, not the whole history. At 32k, missing 2k tokens costs 0.64 s on the 70B.
- Fitted latency model (`archive/preliminary/results/exp1_prefill_model.json`), used by Exp 2: TTFT = a + b·n + d·n·(c + n/2), with n tokens prefilled on top of c cached. Median relative error is 2.6% for the 70B and 14% for the 8B, where fixed overhead dominates the short points.

**Caveats**
- The 70B is an FP8 checkpoint from RedHat, not Meta's bf16 weights.
- One H200, one request at a time. There is no concurrent load, so this is not serving latency under traffic.
- Client-side timing includes about 1–5 ms of HTTP/streaming overhead. Server-side TTFT from vLLM's `/metrics` is recorded alongside it.
- Histories are concatenations of several ultrachat conversations, not one naturally long conversation.

## Experiment 2: How much prefill is caused by switching?

**Data choice.** tau2-bench ships task definitions only, with no trajectories, and we did not run agents. BFCL v4 `multi_turn_base` provides real per-turn user requests, tool docs (used as the system prompt) and the ground-truth calls for each turn: 200 traces averaging 3.7 turns. ultrachat_200k test_sft supplies 1,000 chats with at least 2 turns, averaging 3.2 turns. Everything is tokenized with the Llama 3.1 tokenizer; there are no model calls.

**Simulation.** Each model keeps its own prefix cache for the whole conversation, with no eviction. At each turn the routed model prefills everything it has not cached. Latency comes from the Exp 1 fit. The "ideal transfer" bound treats every switch as free, so only the new turn is prefilled. Policies:
- always-small and always-large (no switches);
- random switching with p ∈ {0.1, 0.2, 0.3, 0.5}, averaged over 10 seeds;
- a heuristic that escalates on hard turns and returns to small after 2 calm turns. On BFCL a turn is hard if it needs ≥ 3 calls or none (a clarification turn). On ultrachat it's hard if the user turn exceeds 300 tokens or mentions code or errors.

MTRouter was not attempted.

| dataset | policy | switches/turn | % prefill tokens from switches | % prefill latency from switches (= ideal-transfer saving) |
|---|---|---|---|---|
| BFCL | heuristic | 0.061 | 17.4% | **27.8%** |
| BFCL | random p=0.1 / 0.2 / 0.3 / 0.5 | 0.08 / 0.15 / 0.22 / 0.36 | 19.9 / 30.2 / 36.1 / 43.4% | 47.2 / 59.3 / 64.6 / 70.0% |
| ultrachat | heuristic | 0.019 | 19.9% | 2.1% |
| ultrachat | random p=0.1 / 0.2 / 0.3 / 0.5 | 0.07 / 0.14 / 0.21 / 0.35 | 34.8 / 50.1 / 58.5 / 67.7% | 22.5 / 31.8 / 36.9 / 42.7% |

The always-small and always-large baselines have 0% by construction. Full table: `archive/preliminary/results/exp2_summary.csv`.

![Share of prefill tokens and of prefill latency caused by switches, by policy, BFCL and ultrachat](archive/preliminary/plots/table_exp2_switch_share.png)

- **BFCL:** switches cost more latency than their token share, because nearly all switch-induced tokens are full 70B re-prefills on escalation, including the large tool-schema system prompt.
- **ultrachat:** the reverse. More of the recompute happens on the cheap 8B when switching back.

**Caveats**
- **Simulated, not measured.** BFCL has no tool outputs, so each call's result is assumed to be 40 tokens, plus a 30-token closing reply per turn.
- Latency comes from the Exp 1 fitted model; the 8B fit has a 14% median error.
- No cache eviction or memory pressure is modelled.
- Traces are short (3–4 turns), so switches/turn is low even for aggressive policies.
- The heuristic is hand-written, not a trained router.

## Experiment 3a: KV cache translation quality (Llama-3.2-3B → Llama-3.1-8B)

**Configs, verified from the model files.** The 3B has 28 layers and the 8B has 32. Both have 8 KV heads of dim 128 and rope_theta 500000, and both use llama3-type RoPE scaling, but with **different factors (32 for the 3B vs 8 for the 8B)**. So keys are mapped before rotation and re-rotated with the 8B's own RoPE.

**Mapper (Heo et al. §3, via [kvtransfer](https://github.com/Susmith4710/kvtransfer) at commit `0d39a44`, vendored).**
- **Layer selection:** for each target layer, the top-k source layers by head-averaged single-source R², averaged over RoPE-stripped K and over V.
- **Map:** centered ridge (λ = 0.01) from the concatenated k×1024 source features to the 1024 target features, separately for K and V.
- **Calibration:** 522 ultrachat train conversations, 150,120 tokens subsampled at stride 4, BOS excluded. Only streaming second moments are stored, never raw KV.
- **BOS position:** the translated cache uses the 8B's own BOS KV at position 0. It is a constant, so free at switch time.
- **Library checks before use:** RoPE strip/re-apply round trip within 6e-8, and k_proj vs cache within 0.2% (bf16). Injecting the 8B's *own* cache reproduces cold NLL to 0.002 nats/token.

**k sweep.** 40 held-out validation conversations, full translation:

| k | ΔNLL vs cold | KL(cold ‖ translated) | held-out R² K / V |
|---|---|---|---|
| 1 | −0.008 ± 0.033 | 0.107 ± 0.018 | 0.814 / 0.630 |
| 4 | +0.002 ± 0.016 | 0.057 ± 0.007 | 0.847 / 0.698 |
| **8 (used)** | +0.008 ± 0.014 | **0.049 ± 0.007** | 0.854 / 0.713 |

![ΔNLL, KL and held-out R² for k = 1, 4, 8](archive/preliminary/plots/table_exp3a_ksweep.png)

ΔNLL on the reference text could not separate the k values, because its noise (±0.03) exceeds the differences between them. KL to the cold-prefill distribution does separate them, so k was **selected by KL** (decision recorded; diagnostic in `archive/preliminary/experiments/exp3_kv_translate/diag_ksweep.py`, `archive/preliminary/results/exp3_ksweep_diag.json`). k = 1 is clearly worse, as expected.

**Quality on 300 held-out test conversations** (ultrachat test_sft, history 256–6k tokens, median 858):

| condition | n | mean NLL | KL to cold | top-1 agree w/ cold |
|---|---|---|---|---|
| cold prefill (upper bound) | 300 | 1.166 | 0 | 100% |
| hybrid, last 1024 recomputed | 113 | 1.089* | 0.008 | 97.8% |
| hybrid, last 256 recomputed | 297 | 1.182 | 0.025 | 95.8% |
| hybrid, last 64 recomputed | 300 | 1.199 | 0.036 | 94.8% |
| **full translation** | 300 | 1.181 | **0.045** | **93.9%** |
| other conversation's translated cache (control) | 299 | 1.763 | 0.864 | 74.4% |
| no history (lower bound) | 300 | 1.456 | 0.395 | 82.8% |

![KL to cold and top-1 agreement with cold, by cache condition](archive/preliminary/plots/table_exp3a_quality.png)

\* Only conversations with ≥ 1,056 history tokens, so this NLL is not comparable across rows. On the 113 conversations that have every condition, the order is the same; see `archive/preliminary/results/exp3_quality_summary.csv`.

- Full translation recovers 95% of the no-history → cold NLL gap and 88% of it in KL.
- The shuffled-cache control is far worse than having no history, so the gain comes from this conversation's content, not from having any cache at all.
- Hybrid recompute closes the remaining gap smoothly: 1,024 recomputed tokens reach a KL of 0.008.
- Greedy samples: `archive/preliminary/results/exp3_samples.md`. In the first sample, full translation produces exactly the cold-prefill continuation, while no-history says it has no context.

**Timing** (HF transformers, bf16, batch 1). Translation is RoPE strip, all 32 layer maps and RoPE re-apply into a DynamicCache, given the 3B's existing cache:

| history | 512 | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|
| translate | 13.6 ms | 13.6 ms | 14.0 ms | 20.4 ms | 37.2 ms |
| 8B prefill | 18.4 ms | 31.0 ms | 59.4 ms | 120.8 ms | 254.4 ms |
| speedup | 1.4× | 2.3× | 4.2× | 5.9× | 6.8× |

![Translate time and 8B prefill time against history length](archive/preliminary/plots/table_exp3a_timing.png)

**Caveats**
- **Small pair:** this is a proxy pair (3B → 8B), not the 8B → 70B escalation timed in Exp 1.
- **One data domain:** ultrachat only, with histories mostly under 2k tokens; the median is 858.
- **Timing setup:** timing is in HF transformers, not vLLM, and assumes the 3B's cache already exists at switch time.
- **Precision mismatch:** quality evals ran the mapper's matmul in fp32, while timing used bf16.
- **Mapper size:** at k = 8 the mapper has 537M parameters (≈ 1.07 GB in bf16). That's a real memory cost, not counted here.
- **Short-history gaps:** the hybrid-1024 row covers only the 113 longest conversations.

## Experiment 3b: Does transfer quality vary per conversation, and can we predict it?

**Quality loss per conversation.**
- **Primary (decided after the k sweep):** KL(cold ‖ full translation), averaged over target tokens.
- **Secondary:** ΔNLL, i.e. NLL(translated) − NLL(cold) on the reference turn, as originally specified. It is reported in full in `archive/preliminary/results/exp3b_predictors_nll.csv` and `archive/preliminary/plots/exp3b_*_nll.png`.
- **"Bad transfer":** the top quartile of loss.
- **Signal rules:** every signal uses only the history. Each signal's "higher = worse" direction was fixed in advance, so an AUROC below 0.5 means the signal points the wrong way. CIs come from 2,000 bootstrap resamples. The logistic regression is 5-fold cross-validated, split by conversation.

**How much does it vary?** (KL, n = 300) Mean 0.045, median 0.032, p10 0.015, p90 0.091, max 0.69 nats/token. 18% of conversations exceed 2× the median, and the worst 10% account for 31% of the total loss.

![Histogram of per-conversation transfer loss](archive/preliminary/plots/exp3b_loss_hist.png)

| signal (cost at switch time) | Spearman ρ [95% CI] | AUROC [95% CI] |
|---|---|---|
| CV logistic regression (64-token probe + free features) | 0.61 [0.53, 0.68] | **0.83** [0.77, 0.88] |
| **tail probe rel. L2, N = 64** (recompute 64 tokens) | 0.59 [0.51, 0.67] | **0.81** [0.75, 0.86] |
| tail probe cosine, N = 64 | 0.59 [0.51, 0.67] | 0.80 [0.75, 0.86] |
| tail probe rel. L2, N = 256 (n = 297) | 0.50 [0.41, 0.59] | 0.80 [0.74, 0.86] |
| 3B mean NLL over history (free) | 0.37 [0.26, 0.47] | 0.74 [0.66, 0.80] |
| 3B mean entropy over history (free) | 0.34 [0.23, 0.44] | 0.72 [0.64, 0.79] |
| tail NLL diff (8B − 3B), N = 64 | 0.10 [−0.01, 0.20] | 0.57 [0.50, 0.64] |
| fraction code / digits / JSON | 0.14 / 0.14 / 0.04 | 0.57 / 0.56 / 0.49 |
| random | 0.10 [−0.02, 0.21] | 0.55 [0.47, 0.62] |
| history length / number of turns | −0.19 / −0.11 | 0.40 / 0.44 (longer histories transfer *better*) |

![AUROC and Spearman correlation with 95% intervals for each signal](archive/preliminary/plots/table_exp3b_predictors.png)

The tail probe is not a proxy for history length: its partial Spearman correlation with loss, controlling for history length, is 0.57.

**Gating** (`archive/preliminary/plots/exp3b_gating_curve.png`). Conversations are sorted by predicted risk; the safest fraction is transferred and the rest fall back to cold prefill. Time saved per conversation = 8B prefill time − translation time, both fitted from the timing table. Probe signals pay their N-token recompute on *every* conversation.

**Timing correction (2026-11-23).** The original saving estimates below and in the gating-curve plot omit the cost of translating the prefix on conversations that the probe later rejects. That translated prefix is needed to run the probe, so the saving estimates are optimistic. The table is retained as a record of the original analysis; use its KL-loss results, not its saving estimates, as evidence. The revised slide figure above reports KL only.

| transfer fraction | oracle (speedup kept / loss incurred) | random | tail probe rel. L2 (N = 64) | CV logistic regression |
|---|---|---|---|---|
| 50% | 54% / 23% | 47% / 46% | 44% / 32% | 41% / 31% |
| 75% | 78% / 46% | 73% / 69% | 68% / 55% | 68% / 53% |
| 90% | 93% / 69% | 89% / 87% | 82% / 76% | 81% / 76% |

![Gating curves: quality loss against fraction transferred and against prefill-time saving kept](archive/preliminary/plots/exp3b_gating_curve.png)

The table's rows are points on the right-hand panel's curves.

**Filled-in headline:**
- Transfer quality varies by **~6× across conversations** (p10 → p90 of KL), and the worst 10% carry 31% of the loss.
- **The 64-token tail probe** predicts bad transfers with **AUROC 0.81** [0.75, 0.86].
- **At 75% transferred**, the check incurs **21% less KL than random selection** (mean KL 0.0248 vs 0.0315 over all 300 conversations). This is evidence of ranking prediction mismatch, not of preserving answer accuracy or reducing end-to-end latency.

**Caveats; read these before presenting**
- **The headline depends on KL as the quality measure.** With the originally specified ΔNLL on the reference turn, prediction is weak:
  - best signal: CV logistic regression, AUROC 0.67 [0.60, 0.74];
  - 64-token probe: 0.62 [0.54, 0.69];
  - all others overlap random.

  This is consistent with ΔNLL being dominated by noise from the reference text: 35% of conversations have *negative* ΔNLL, and its coefficient of variation is 5.6. It is still a real limitation, since KL measures deviation from the 8B's own cold behavior, not task quality.
- **The probe's cost cuts into the saving.** It is charged at 64/L of the 8B's prefill time, which is large here because histories are short (median 858 tokens). The cost shrinks for long histories, where transfer matters most.
- **Scope:** one model pair, one domain (ultrachat), 300 conversations, top quartile = 75 "bad" ones.
- **Gating time is modelled**, from the timing fit and 8B prefill in HF transformers, not measured end to end. The original model also omits translation on probe-rejected conversations; its saving estimates need correction before use as latency evidence.

## Benchmark shape: CoQA and QuAC turn statistics

Not one of the three experiments: descriptive statistics of the two benchmarks the main pipeline (`kvroute/`) labels, added 2026-11-22.

**What was computed.** Each dataset's own `train` portion, as public parquet from the Hub (`stanfordnlp/coqa` on `main`; `allenai/quac` on `refs/convert/parquet`), read with pandas on a laptop. No model and no tokenizer: lengths are **whitespace-separated words**, not Llama tokens (roughly 1.3 tokens per word). QuAC's trailing `CANNOTANSWER` is stripped from the passage, as the adapter does. Std is the sample standard deviation.

![Turns per conversation, CoQA and QuAC](plots/bench_turns_per_conversation.png)

![Words per question, gold answer and passage, CoQA and QuAC](plots/bench_words_per_turn.png)

Each panel prints its own median, mean, min, max and std; the same numbers, with n and p90, are in `results/bench_turn_stats.csv`.

- CoQA conversations pile up at exactly 20 turns (a third of them) and 10; QuAC's run 4 to 12.
- The spike at one word in QuAC's gold answers is the literal `CANNOTANSWER`: **17.3%** of them (14,459 of 83,568).
- The passage dominates: a CoQA turn adds about 8 words to a ~270-word passage, a QuAC turn about 19 to ~390.
- Estimated from these word counts, a full conversation's history ends around 1,000 tokens in either benchmark, chat-template overhead included. That is the short-context regime.

**Caveats**
- **Words, not tokens**, and the ~1,000-token history figure is an estimate, not a tokenizer run.
- **Gold answers, not model answers.** Labelling histories carry what the source model wrote, which can be longer, especially on CoQA.
- **The CoQA file is not exactly the split population.** The raw file has 7,199 conversations / 108,647 turns; `splits/coqa.json` covers 7,080 / 108,508. The 119 the adapter drops were not traced. QuAC matches its split exactly.
- The dataset revisions were not pinned.

## Ridge transfer beside Heo et al. (preliminary, 2026-11-23)

Not one of the three experiments: the first records from the main pipeline (`kvroute/labels/run.py`, commit `36dc883`, clean tree) set beside the numbers Heo et al. report (arXiv 2608.03893, Tables 1 and 5 and §4.6). **Preliminary**: a snapshot taken mid-run, 20 conversations per benchmark and split.

![Retention, translate-vs-re-prefill speedup and per-turn CoQA loss, ours beside Heo et al.](archive/preliminary/plots/heo_compare.png)

**What was measured (ours).** Llama-3.2-3B ↔ Llama-3.1-8B on a dedicated A40, bf16, ridge k = 8 calibrated on UltraChat. Timings are the median of 5 runs after 2 warmup. 3B → 8B pools train and test (40 conversations per benchmark); 8B → 3B is train only (20).

| | Heo et al. | ours |
|---|---|---|
| Accuracy kept, small → large | 42–98% over six pairs (four at 73–98%) | 98% CoQA (F1 0.685 vs 0.702), 87% QuAC (0.308 vs 0.355) |
| Re-prefill ÷ translate, small → large | 4× at 64 tokens, 17× at 8K, 25× at 32K | 2.5× at ~590 tokens, 2.6× at ~920 |
| Re-prefill ÷ translate, large → small | 3× to 7× | 1.4× |
| CoQA loss by turn | gap +1.7 points over turns 1–10 up; +0.33 points/turn down | fitted −0.70 points/turn up, +0.86 down, inside the noise |

- Quality sits in their good tier; the speedup is below theirs at these history lengths.
- The per-turn panel supports no claim: each point is 16–40 turns and swings from −7 to +14 points.

**Caveats**
- **Not like-for-like.** They never test this pair (theirs: Qwen3, Llama 3.1 8B → 70B, Ministral 3). Their retention is on ARC-C, HellaSwag, WinoGrande, MMLU and GSM8K, calibrated on FineWeb-Edu; their CoQA result is a figure for Qwen3 14B ↔ 32B only, alternating models every turn, where ours hands off once per turn from the source's own history.
- **Timing protocols differ.** Theirs is the mapper alone against a re-prefill without the LM head, 50 warmup + 30 trials, on their hardware. Ours is cold's `prefill_ms` over `translate_ms` (per-turn median of the ratio).
- **Retention flatters this pair.** The 3B alone scores about what the 8B does here (CoQA 0.68 vs 0.69, QuAC 0.37 vs 0.39 on their own trajectories), so high retention does not show the transfer carried anything the small model lacked.
- **No intervals**, and the 8B → 3B test split had not been labelled when the snapshot was taken.
- The paper was read from the Papers with Code copy, which was cut off partway through the appendices.

## Safety predictor at the 20-conversation checkpoint (preliminary, 2026-11-23)

Not one of the three experiments: Part B of the main pipeline (`kvroute/predict/train.py`, commit `36dc883`, clean tree), trained at the first checkpoint of the A40 labelling run. For each direction and lossy handoff it predicts, from inputs available before the handoff, whether the turn will be safe (`score_drop ≤ 0` and KL to cold ≤ 0.05). **Preliminary**: a final version trains on twice the conversations at the end of the run.

![What the predictor would say on each test turn, and whether it was right, per handoff and direction](archive/router/plots/predictor_decisions.png)

**How to read it.** The predictor does not choose a handoff; it outputs a probability that one given handoff is safe on this turn, and the router decides. Here a turn counts as "says transfer" when that probability is at least 0.5, which is an illustration, not the router's rule. Each bar is the 444 test turns of one handoff, split by what the predictor said and what happened. Counts are in `archive/router/results/predictor_decisions.csv`.

| handoff | 3B → 8B: says transfer | right when it does | safe overall | 8B → 3B: says transfer | right when it does | safe overall |
|---|---|---|---|---|---|---|
| translated | 21% | 37% | 37% | never | n/a | 24% |
| hybrid_64 | 75% | 50% | 48% | 25% | 53% | 40% |
| hybrid_256 | 97% | 61% | 61% | 68% | 61% | 55% |
| text summary | never | n/a | 21% | never | n/a | 21% |

- **It mostly follows the base rate.** Where most turns are safe (hybrid_256) it says transfer on nearly all of them; where most are unsafe (text summary, translated going down) it never does.
- **When it says transfer it is right about as often as the handoff is safe overall**, so it adds little turn-by-turn selection. The exception is going down: 53% against 40% on hybrid_64, 61% against 55% on hybrid_256.

**How it is trained and chosen.** Each model is a classifier (logistic regression or gradient-boosted trees) fitted to the safe / unsafe label by minimising log loss, not accuracy. Hyperparameters and the headline feature set are chosen by AUROC, which measures ranking: how often a safe turn is scored above an unsafe one. The second figure shows that number.

![Test AUROC and share of the random-to-oracle gap closed, per handoff and direction](archive/router/plots/predictor_ckpt20.png)

**What was measured.** Llama-3.2-3B ↔ Llama-3.1-8B, CoQA and QuAC. Trained on 20 train conversations per benchmark, hyperparameters chosen by conversation-grouped cross-validation on train, scored on 20 test conversations per benchmark (444 turns per handoff). The headline model is the feature set that selection picked, without looking at test.

| handoff | AUROC 3B → 8B | AUROC 8B → 3B | gap closed 3B → 8B | gap closed 8B → 3B |
|---|---|---|---|---|
| translated | 0.52 | 0.57 | 6% | 13% |
| hybrid_64 | 0.57 | 0.60 | 15% | 27% |
| hybrid_256 | 0.53 | 0.61 | 13% | 23% |
| text summary | 0.69 | 0.62 | 34% | 14% |

- On the handoffs a router would use (translated, hybrid), the predictor is close to guessing.
- The leaky upper bound, which reads the translated cache against the target's true cache, is no better (its best model scores 0.52–0.60 on translated and hybrid), so the weakness is not specific to the deployable feature sets.
- The text summary (`text` in the records) is the most predictable handoff and the one least worth choosing: it is the slowest and unsafe on about 80% of test turns.

**Caveats**
- **No intervals.** 40 test conversations; differences of a few hundredths of AUROC between rows are not established.
- **The label is mostly a KL threshold.** F1 rarely moves on these benchmarks, so the predictor is in effect asked whether KL crosses 0.05; another threshold could change these numbers.
- **Small training set**, and dev was not labelled yet, so selection used cross-validation on train.
- All eight feature-set and model rows per handoff are in `archive/router/results/predictor_ckpt20_summary.csv`.

## Router simulation at the 20-conversation checkpoint (preliminary, 2026-11-23)

Not one of the three experiments: Part C of the main pipeline (`kvroute/route/simulate.py`, commit `51b6088`, clean tree, run on a laptop), replaying the checkpoint's label records. The predictor above only scores handoffs; the **router** is what chooses, each turn, which model answers and how the history reaches it. **Preliminary**, and so far a null result for routing on this pair.

![Share of test turns on which each policy stays, resumes, re-reads cold or uses a translating handoff](archive/router/plots/router_choices_ckpt20.png)

**What was simulated.** 40 test conversations (444 turns), Llama-3.2-3B ↔ Llama-3.1-8B, CoQA and QuAC. Quality, handoff-loss and latency estimates are fitted on the train conversations only. The plot is at μ = 0.01 (the per-model cost weight); λ is the price of latency. `oracle` sees the true outcomes and is an upper bound, not a policy.

| policy | F1 | mean TTFT | turns on the 8B | how it switches |
|---|---|---|---|---|
| always small (3B) | 0.615 | 24 ms | 0% | never |
| always large (8B) | 0.582 | 38 ms | 100% | never |
| cold-switch router, λ = 1e-4 | 0.610 | 59 ms | 39% | cold re-read, 42% of turns |
| ours, λ = 1e-4 | 0.606 | 38 ms | 39% | resume 34%, cold 7%, hybrid_64 1% |
| ours, λ = 1e-3 | 0.602 | 33 ms | 23% | resume 20%, hybrid_64 8% |
| oracle, λ = 1e-4 | 0.715 | 57 ms | 19% | resume 17%, translated 7%, others 9% |

- **`always small` is not beaten by any real policy.** On these test conversations the 3B scores higher than the 8B (CoQA 0.721 vs 0.684, QuAC 0.352 vs 0.328) and is faster, so every switch to the 8B costs time without buying quality.
- **Our router never picks `translated` or `hybrid_256`**, at any λ or μ in the sweep, and picks `hybrid_64` on at most 9% of turns. Its switches are almost all `resume`, which reuses a cache the model already holds.
- **Against the cold-switch router, ours cuts TTFT by about a third at the same F1** (38 ms vs 59 ms at λ = 1e-4). That saving comes from `resume`, not from translation, and it assumes the earlier cache is still resident.
- **The per-turn predictor changes nothing.** `ours` and the version that uses a flat average risk (`ours_base_rate`) are within 0.005 F1 and 0.1 ms of each other at every setting checked.
- **There is headroom the estimates do not find.** The oracle reaches 0.715 by choosing the right model each turn, about 0.10 above every real policy.

![Quality versus response latency across the checkpoint's latency settings, with separate CoQA and QuAC panels, single-model baselines and an oracle upper bound](archive/router/plots/paper_router_ckpt20.png)

This paper-style view shows all latency settings at μ = 0.01, with a logarithmic time axis and separate panels for the 20 CoQA and 20 QuAC test conversations. Curves connect settings of the same policy, not successive conversation turns. [Full comparison with all policies and pooled results](archive/router/plots/f4_frontier_ckpt20.png).

**Caveats**
- **Question-text features were off** in this run: the benchmark data is not on the laptop, so the quality estimate used the remaining features only. The same simulation on the pod would have them.
- **Path independence is assumed**: a turn's outcome is taken to depend only on who answers and how its context arrives, not on how earlier turns were routed. The live router exists to test that.
- **Switch direction is not broken out** in the simulator's output; "turns on the 8B" is the nearest summary.
- **No intervals**, 40 test conversations, and μ = 0.01 uses parameter counts (3 : 8) as the cost ratio, which the team has not settled.
- Every policy, λ and μ is in `archive/router/results/route_sim_ckpt20.csv`.

## ConvFinQA: is there a 3B → 8B gap to route on? (2026-11-29)

Not one of the three experiments: a go/no-go check for a new benchmark before labelling it in full. The router simulation above found nothing to gain from switching models, because on CoQA and QuAC the 3B scored at or above the 8B. ConvFinQA is the most promising replacement: among the ten conversational QA sets in ChatRAG-Bench, it is the one where model scale matters most, **+18.6** points from Llama 3 8B to 70B Instruct, against +1.7 on CoQA and +3.4 on QuAC (ChatQA, arXiv 2401.10225, Table 2). That is 8B → 70B, so the 3B → 8B gap had to be measured.

**There are two measurements, and they disagree.**

| | own-history test (this section) | gold-history probe (`labels/gap_probe.py`) |
|---|---|---|
| history the models see | the 8B's own answers | the gold answers |
| conversations | 60, the `convfinqa-pilot` branch's train split | 100, `main`'s dev split |
| scorer | strict (below) | the first one: within 1% of the gold, ×100 and ÷100 always accepted |
| **8B − 3B** | **+5.3** [−0.6, +11.2] number only; **+4.6** [−1.8, +10.6] worked | **+11.0** |

The first scorer inflates a gap: on the number-only test it read **+8.6** [3.4, 13.9] before the tolerance was removed (below). The probe stores every reply, so it can be rescored without a GPU (`python -m kvroute.labels.gap_probe --config gap_probe_convfinqa --rescore`). **That rescoring decides whether the full 3B ↔ 8B labelling on ConvFinQA is worth running.** It is pending, because the probe's outputs are on the machine that ran it.

**What the own-history test measured.**
- **The benchmark.** ConvFinQA (Chen et al., EMNLP 2022): short conversations (3.7 questions on average) of numerical questions about one financial report, given as text plus a table. Each turn has a gold number. From its gold program, each turn is either a **lookup**, a number read off the report (35% of turns), or **arithmetic** on earlier answers (65%).
- **The run.** One pass of the 8B → 3B direction on the 8B's own conversation history. The 8B answers each turn to build the history, and the 3B answers the same turn twice: with the history (`cold`) and without it (`nohist`). Both models are therefore scored on identical inputs at every turn: the 3B's score is `task_score`, and the 8B's is `task_score + score_drop`, since on a downgrade `score_drop` is measured against the 8B (`labels/gap.py`).
- **The sample.** 60 train conversations (152 scored turns, turn 0 excluded), in two prompt styles: the number only (`direct`), and a few lines of working followed by `Answer: <number>` (`reasoning`).
- **Setup.** Greedy decoding, bf16, one dedicated A40 on Runpod, commit `d3dd29d` on branch `convfinqa-pilot`, clean tree. That branch had its own ConvFinQA adapter, built in parallel with `main`'s: `train.json` only, its own split, a prompt asking for percentages. `main` keeps Audrey's adapter (`train.json` + `dev.json`, its own split, a prompt asking for decimals), now with the same strict scorer.
- **Scoring.** Binary. A reply is correct when it equals the gold rounded to the reply's own precision, with at least two significant figures. A percentage and its fraction count as equal where a percentage is in play (14.1% for a gold of 0.14136); a sign error counts as wrong.

| | **number only** | **worked answers** |
|---|---|---|
| 3B / 8B, all 152 turns | 40.8 / 46.1 | 48.7 / 53.3 |
| **gap, 8B − 3B** [95% CI] | **+5.3** [−0.6, +11.2] | **+4.6** [−1.8, +10.6] |
| arithmetic turns (111): 3B / 8B (gap) | 26.1 / 33.3 (+7.2) | 39.6 / 44.1 (+4.5) |
| lookup turns (41): 3B / 8B (gap) | 80.5 / 80.5 (0.0) | 73.2 / 78.0 (+4.9) |
| only the 8B right / only the 3B right | 10.5% / 5.3% of turns | 11.8% / 7.2% of turns |
| the 3B without the history | 20.4 (history adds 20.4) | 31.6 (history adds 17.1) |
| replies with no answer in them | 3.3% | 2.0% |

Scores are accuracy out of 100. Intervals are a 95% bootstrap over conversations. Both full reports, including per-turn-index rows, are in `archive/router/results/convfinqa_gap_{direct,reasoning}.{csv,json}`.

- **On the model's own history, the gap is small, and a router could not find it turn by turn.** With worked answers the 8B leads by the same amount on lookups and on arithmetic, so the kind of question gives no signal. The two models disagree on about a fifth of turns, but in both directions (11.8% vs 7.2%), which looks more like chance than a capability a router could predict.
- **Showing the working helped the 3B more than the 8B.** On arithmetic turns, the 3B rose from 26 to 40 and the 8B from 33 to 44.
- **The benchmark itself works.** Turns depend on their history (17–20 points lost without it), and only 2–3% of replies held no parseable answer.
- **Why the two measurements could both be right.** On gold history the 3B never inherits its own earlier mistakes, while here it inherits the 8B's history, which is mostly right either way. So the probes ask slightly different questions; the scorer difference is the first thing to remove before comparing them.

**The first scorer credited arithmetic slips.** Its 1% tolerance accepted "25487" for 25,587, and it read +8.6 [3.4, 13.9] here with number-only answers. Removing the tolerance lowered the 8B more (55.3 → 46.1) than the 3B (46.7 → 40.8): the 8B's near misses had been counted as correct too. These records keep the 8B's score but not its answer text, so they could not be rescored; both styles were rerun with the fixed scorer, and only those numbers appear in the table.

**Caveats**
- **60 conversations**, so each interval spans about ±6 points. A true gap of 5 points would need roughly two to three times as many conversations to separate from zero.
- **The split differs from `main`'s.** The 60 conversations came from the `convfinqa-pilot` branch's train split, so some may fall in `main`'s dev or test split. Nothing was tuned on them.
- **Binary scores**: a turn's `score_drop` can only be −1, 0 or 1. The gold answer's NLL is recorded but not analysed here.
- **Quality only.** The timings in these records were not looked at.
- **The records are not in the repo**, because `kvroute/data/` is never committed. They are on Ben's laptop (`kvroute/data/pilot_runpod_2026-11-29/`, with the logs and the first run's records) and in a tarball the team can share.

## Rebuilding part of a translated cache: how much, and which part? (2026-11-30)

A translated cache costs some quality. The target can buy it back by recomputing part of the history itself, at some cost in time. This study measures both sides of two choices: **how much** to recompute (`hybrid_N`: the last N tokens, N = 16 to 1,024), and **which part** (`recompute_S`: the document; the dialogue, meaning every earlier turn; ConvFinQA's text before the table, the table, and the text after it; and, scattered through the dialogue, the earlier questions, the earlier answers, or the chat template's special tokens). Each handoff is compared with `cold` on the same turn, so the study needs no capability gap between the models.

**Setup.**
- **The pair:** 3B → 8B with the chat-calibrated ridge translator (`primary_ridge_k8`, fitted on an H200 on 2026-11-23). The history is the 3B's own (`src` rollout), and the shared system-prompt prefix is resident on the target, as in every labels run.
- **The sample:** dev split. 60 ConvFinQA conversations (163 scored turns), 30 CoQA (387) and 30 QuAC (196). Median histories: 1,040, 560 and 910 tokens.
- **The run:** greedy decoding, bf16, one dedicated A40, commit `81f2281`, clean tree. Timings are the median of 5 repeats after 2 warmups.
- **The measures:** ConvFinQA accuracy and CoQA/QuAC F1, out of 100. "Loss" is `cold`'s score minus the handoff's on the same turns. KL is to `cold`, over the first 64 tokens of `cold`'s reply. Intervals are 95%, resampling whole conversations; "A gains over B" is tested on the turns both ran.

![Loss against cold and KL to cold, against the share of the history recomputed, for ConvFinQA, CoQA and QuAC](plots/f5_rebuild.png)

*Loss against `cold` (top) and KL to `cold` (bottom), against the share of the history the target recomputed. Blue: the last N tokens. Orange: one part. Dashed: translating everything. Bars: 95% intervals. Hollow: run on fewer than 90% of turns, because an N longer than the history is skipped.*

**How much: recomputing the last 64–128 tokens recovers most of the loss, at almost no extra cost.**

| loss against `cold` [95% CI] | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| no history (`nohist`) | 31.9 [22.9, 40.9] | 13.2 [8.1, 18.0] | 7.2 [2.5, 11.8] |
| translated | 12.3 [4.9, 19.4] | 5.6 [1.8, 9.5] | 5.6 [2.0, 8.8] |
| last 16 tokens | 7.4 [1.9, 12.5] | 4.0 [0.6, 7.4] | 6.9 [3.7, 9.8] |
| last 64 tokens | 2.5 [−2.0, 7.1] | 2.6 [0.1, 5.2] | 4.7 [1.2, 7.8] |
| last 128 tokens | 0.6 [−3.6, 5.3] | 3.0 [0.9, 5.3] | 5.2 [1.5, 8.9] |
| TTFT ÷ `cold`: translated / last 64 / last 128 | 0.59 / 0.61 / 0.63 | 0.71 / 0.74 / 0.76 | 0.60 / 0.62 / 0.64 |

- **ConvFinQA:** recomputing the last 128 tokens gains **11.7 points [3.1, 19.3]** over translating everything, and is indistinguishable from `cold`. The last 64 gain 9.8 [1.4, 17.4].
- **CoQA and QuAC:** KL falls significantly (last 64 vs translated: −0.102 [−0.140, −0.064] and −0.044 [−0.061, −0.031]), but the F1 gains are not significant: +3.0 [−0.1, 6.1] and +1.0 [−1.9, 3.9]. On QuAC, translating loses only 5.6 points to begin with, and dropping the history entirely loses only 7.2.
- **It is nearly free.** Median TTFT on ConvFinQA: `cold` 200 ms, translated 119 ms, last 64 tokens 122 ms. The recomputed tail goes through the target in the same forward pass as the prompt, so a few dozen extra tokens add a few milliseconds.
- **Beyond ~128 tokens, more buys little.** KL keeps falling (bottom row), but on ConvFinQA the loss is already within noise of zero, and recomputing half the history or more is no faster than `cold` (TTFT ÷ `cold` 0.87–1.15 at 512 tokens).

**Which part: per token recomputed, the dialogue is worth more than the document.**
- **ConvFinQA: the document barely matters.**
  - Recomputing all of it leaves a loss of 7.4 [1.1, 14.0]. That's 82% of the history, at 1.5× `cold`'s TTFT, and no better on score than the last 16 tokens (difference 0.0 [−7.0, 6.9]). The last 16 tokens are better on KL (−0.147 [−0.290, −0.042]).
  - Recomputing the dialogue (7% of the history) leaves 3.1 [−0.7, 7.7].
  - The document's parts on their own do nothing measurable. The losses are 15.3 for the text before the table, 8.0 for the table and 12.3 for the text after it, against 12.3 for translating everything. The smoke run's hint that recomputing the text before the table *hurts* did not hold up: −3.1 [−8.7, 2.6].
- **CoQA and QuAC: the passage matters, roughly in proportion to its size.**
  - Recomputing the passage (61% and 72% of the history) gives the lowest KL of any single part, 0.102 and 0.056. On QuAC it beats the last 16 tokens by 4.1 points [0.2, 8.2].
  - The dialogue, with fewer than half as many tokens (27% and 19% of the history), comes close. Its KL is 0.120 against 0.102 on CoQA (+0.018 [−0.019, 0.058]), and 0.079 against 0.056 on QuAC (+0.023 [0.000, 0.049]).
- **What this design cannot separate.** The dialogue is always the end of the history, so this design cannot tell "the dialogue matters" from "the most recent tokens matter". One hint that recency is not the whole story: on ConvFinQA, the text just before the dialogue (after the table) helps no more than the text at the start.

**The scattered parts.**
- **Special tokens** are the chat template's role and end-of-turn markers, 1.5–8% of the history.
  - Recomputing only these lowers KL on all three benchmarks: −0.128 [−0.222, −0.067] on ConvFinQA, −0.072 [−0.104, −0.043] on CoQA and −0.050 [−0.064, −0.036] on QuAC.
  - On ConvFinQA it also gains 6.1 points [0.0, 11.4].
  - This fits the warning that even a chat-calibrated fit may underfit these tokens, which the first fit translated no better than zeros.
- **Earlier answers vs. earlier questions:**
  - On ConvFinQA, recomputing the answers lowers KL much more than recomputing the questions (−0.181 [−0.261, −0.115]), with fewer tokens (1.7% vs 3.0% of the history).
  - On QuAC the answers are slightly better (−0.023 [−0.033, −0.013]); on CoQA there is no difference.
  - No score difference is significant.

**Costs.**
- **Translation itself is not cheap at these lengths.** It took a median 78, 45 and 70 ms, against `cold` TTFTs of 200, 120 and 190 ms, so translating everything brings TTFT down only to 0.59–0.71 of `cold`. Exp 3a measured the advantage growing with history (1.4× at 512 tokens, 6.8× at 8k). The translator runs in fp32, the obvious place to make it faster.
- **The `recompute_*` timings are an upper bound.**
  - Each recomputed stretch, and then the prompt, is its own forward pass, and one pass of the 8B costs about 20 ms on an A40 just to read its weights.
  - So `recompute_dialogue` reads 0.82× `cold` on ConvFinQA, while the last 64 tokens, nearly the same tokens, read 0.61×. The scattered parts read 1.4–9.4× `cold`.
  - A serving system would batch the stretches into one pass. Compare parts by the share of tokens recomputed, as the figure does.

**What it means for the router.** The cheap handoff to offer is `hybrid_64` or `hybrid_128`, not `translated`: almost the same TTFT, and on ConvFinQA the difference between a large loss and none.

**Caveats**
- **Dev split, one pair (3B → 8B), 30–60 conversations per benchmark.** Nothing was tuned on these turns, but a hybrid size chosen from them should be confirmed on test.
- **The gold-answer NLL is in the report (`dNLL`), but not its "share of the gap closed".** That share is undefined on CoQA, where dropping the history gave the gold answers a *lower* NLL than `cold`, and noisy on ConvFinQA and QuAC, where the gap is small.
- **The longest tails describe longer conversations only.** `hybrid_512` and `hybrid_1024` skip turns whose history is shorter than N (hollow in the figure).
- **The records are not in the repo.** They are on Ben's laptop (`kvroute/data/rebuild_runpod_2026-11-30/`). The report, with intervals and the comparisons above, is `results/rebuild_2026-11-30.{csv,json}`.

## Recomputing what the annotators marked: evidence vs. recency vs. random (2026-12-01)

Ben's rebuild study (above) asked how much of a translated cache to recompute, and which segment. This asks whether the specific tokens matter: recompute the document spans that human annotators marked as supporting this turn's answer, and compare that with recomputing exactly as many tokens chosen by recency, or at random.

**Setup.**
- **The pair, sample and run:** the same as the rebuild study.
  - 3B → 8B with `primary_ridge_k8`, `src` rollout, resident shared prefix.
  - Dev split: 60 ConvFinQA conversations (163 turns), 30 CoQA (387) and 30 QuAC (196), the same conversations as the rebuild study.
  - One dedicated A40, commit `f274f34`, clean tree. Timings are the median of 5 repeats after 2 warmups.
  - The anchors (`translated`, `hybrid_64`, `hybrid_128`, `recompute_dialogue`) reproduce the rebuild study's numbers exactly, so the two studies' tables can be read side by side.
- **The evidence comes from each dataset's own human annotations** (`conv.meta["evidence"]`, branch `evidence-recompute`):
  - CoQA: the annotator's rationale span.
  - QuAC: the first annotator's gold span, which is the answer itself. Turns answered `CANNOTANSWER` have no evidence and are skipped.
  - ConvFinQA: FinQA's `gold_inds` sentences and table rows, for the source question each turn decomposes. This is per question, not per turn: every turn of one chain shares them.
- **Three conditions, each recomputing the same number of tokens on every turn:**
  - `recompute_evidence`: the annotated spans.
  - `recompute_decoy`: as many spans of the same lengths, at random places elsewhere in the document (seeded, never on the evidence).
  - `recompute_recent`: the same number of tokens at the end of the history.
- **Unions:** `recompute_evidence_dialogue` and `recompute_decoy_dialogue` add every earlier turn, the rebuild study's best single part.
- **Budget:** the evidence is small, a mean of 5.2%, 2.0% and 2.4% of the history (ConvFinQA, CoQA, QuAC).
- **Turns compared:** the CoQA and QuAC rows for the evidence conditions cover the turns that have evidence (378 of 387 and 162 of 196). Every comparison below is paired on the turns both conditions ran.

**Loss against `cold`, in points** (95% CI, resampling conversations; negative = better than `cold`):

| | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| translated (recompute nothing) | 12.3 [4.9, 19.4] | 5.6 [1.8, 9.5] | 5.6 [2.0, 8.8] |
| decoy (random, same size) | 13.5 [6.2, 20.6] | 7.0 [3.5, 10.7] | 8.5 [5.0, 12.1] |
| recent (last tokens, same size) | 3.1 [−1.8, 7.8] | 5.0 [1.9, 8.5] | 8.1 [4.1, 12.1] |
| **evidence** | 3.1 [−4.6, 10.1] | **−1.4** [−4.7, 2.1] | **−4.5** [−8.6, −0.1] |
| `hybrid_128`, for scale (14 / 24 / 14% of the history) | 0.6 [−3.6, 5.3] | 3.0 [0.9, 5.3] | 5.2 [1.5, 8.9] |
| dialogue | 3.1 [−0.7, 7.7] | 1.2 [−1.0, 3.4] | 4.2 [−0.0, 8.6] |
| decoy + dialogue | 3.7 [0.0, 8.2] | 2.2 [0.1, 4.2] | 3.1 [−0.7, 7.1] |
| **evidence + dialogue** | **0.0** [−3.0, 2.9] | −1.2 [−3.2, 0.7] | **−6.6** [−11.1, −2.4] |

**Paired gains of the evidence**, in points [95% CI] (positive = evidence better), with the KL change (negative = closer to `cold`):

| | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| evidence vs decoy | **+10.4** [4.8, 16.2]; KL −0.073 | **+8.3** [5.5, 11.8]; KL −0.061 | **+13.0** [8.3, 17.4]; KL +0.002 |
| evidence vs recent | 0.0 [−6.8, 7.5]; KL **+0.227** | **+6.4** [2.9, 10.5]; KL −0.010 | **+12.6** [8.4, 16.7]; KL +0.011 |
| evidence + dialogue vs dialogue | +3.1 [−1.2, 8.2]; KL −0.057 | **+3.2** [1.2, 5.4]; KL −0.026 | **+11.1** [7.2, 14.9]; KL −0.002 |
| evidence + dialogue vs decoy + dialogue | +3.7 [−0.6, 9.0]; KL −0.057 | **+3.4** [1.3, 5.6]; KL −0.027 | **+9.7** [6.1, 13.6]; KL +0.001 |

**What it shows.**
- **The tokens matter, not just how many.** Random spans of the same size recover nothing: decoy is no better than translating everything, on all three benchmarks. So the rebuild study's gains are not "any recompute helps".
- **On CoQA and QuAC, the annotated evidence beats recency at the same budget** by 6.4 and 12.6 points. On CoQA it recovers everything translation lost with 2.0% of the history, where `hybrid_128` rebuilds 24% and still loses 3.0.
- **On ConvFinQA, recency ties with the evidence on score and is closer to `cold`** (KL 0.151 vs 0.378). That fits its coarse, per-question evidence. The two together match `cold` (loss 0.0 [−3.0, 2.9]) with the lowest KL of any condition (0.076), at 12% of the history rebuilt.

**On QuAC, the evidence beats `cold` itself.** The loss is −4.5 [−8.6, −0.1], and −6.6 [−11.1, −2.4] with the dialogue. A repair can at best match the fully exact cache, so something else is going on.

**A follow-up, from the records alone (no GPU): a recomputed span pulls the answer only where the answer already lies.** The hypothesis was that exact KV stands out against translated KV and draws the answer to itself wherever it is.
- **If so, a decoy should attract the answer.** `recompute_decoy` makes a random span exact, so the answers should copy the decoy's text more often.
- **The measure:** `python -m kvroute.labels.pointer` scores how much of each answer comes from the evidence text, and from the decoy text.
  - CoQA / QuAC: the share of the answer's words found in the span.
  - ConvFinQA: whether the answer's number is among the span's numbers.
- **The spans are reproduced exactly** from the tokenizer, and match the pod's token counts on all 703 turns.
- Report: `archive/preliminary/results/pointer_2026-12-01.{json,txt}`.

Paired by turn; positive means the condition's answer draws more on that span [95% CI]:

| | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| decoy vs translated, on the decoy's text | +0.000 [0.000, 0.000] | +0.008 [0.002, 0.017] | +0.014 [0.002, 0.028] |
| decoy vs cold, on the decoy's text | +0.013 [0.000, 0.033] | +0.009 [−0.001, 0.022] | −0.018 [−0.037, 0.001] |
| evidence vs translated, on the evidence's text | +0.013 [−0.025, 0.053] | **+0.093** [0.062, 0.126] | **+0.114** [0.068, 0.156] |
| evidence vs cold, on the evidence's text | +0.025 [−0.013, 0.061] | **+0.049** [0.018, 0.081] | **+0.057** [0.015, 0.097] |

- **A random exact span barely pulls the answer.** At most 1.4% more of the answer's words, and on QuAC less than under `cold`. That matches the scores: decoy is no better, and no worse, than translating everything. So "any exact span attracts the answer" is ruled out as the main effect.
- **The evidence span pulls hard,** 9–11% of the answer's words on CoQA and QuAC, and 5–6% more than under `cold`.
- **So exactness helps where the model is already looking.** In a translated cache, the relevant span is noisy and competes with noisy neighbours; made exact, it wins. In `cold`, every neighbour is exact too. This is an interpretation, not a measured mechanism: it would take the attention weights to confirm it.
- **Two consequences for a predictor of the evidence:**
  - **It would earn the beyond-`cold` gain honestly.** The gain comes from the right span being exact, not from an oracle leaking the answer.
  - **A wrong guess is cheap.** A wrong span behaves like the decoy, about as good as translating, so mispredictions cost little.
- **On ConvFinQA neither effect shows.** Its answers are computed numbers rather than copies, so a number-in-span test is crude, and its evidence is per question.

**Caveats.**
- **The evidence comes from annotations, so it is not available before answering.** A deployment needs a predictor of it from the question; that is the next step.
- **ConvFinQA's evidence is per source question,** shared by every turn of a chain.
- **QuAC's evidence is its answer.**
- **TTFT is an upper bound for the evidence conditions:** 0.8–1.5× `cold`, because each scattered span is its own forward pass, as for `recompute_special`. Compare by the share rebuilt.
- **Dev split only, 30–60 conversations per benchmark.** Nothing was tuned on these turns.
- **The records are not in the repo.** They are on Audrey's laptop (`kvroute/data/evidence_runpod_2026-12-01/`, with the logs). The reports are `archive/preliminary/results/evidence_2026-12-01.{csv,json}` and `archive/preliminary/results/pointer_2026-12-01.{json,txt}`.

## Finding the evidence without annotations: BM25, offline (2026-12-01)

The evidence study's annotated spans are an upper bound, because annotations do not exist at serving time. `kvroute/predict/evidence.py` is the zero-training way to find them:
- **Units:** the document's sentences and table rows.
- **Ranking:** BM25 against this question, the previous one, and the previous assistant message as the history holds it. Never this turn's answer.
- **Offline scoring** is against the annotation on the whole dev split. Here the previous answer is the gold one, an optimistic proxy for the model's own. Reports: `archive/preliminary/results/evidence_retrieval_dev_x{1,4}.{json,txt}`.

| at 1× / 4× the evidence's size | ConvFinQA (1,841 turns) | CoQA (20,043) | QuAC (11,656) |
|---|---|---|---|
| share of the evidence covered: BM25 | 0.43 / 0.57 | 0.40 / 0.56 | 0.18 / 0.33 |
| … random units | 0.09 / 0.22 | 0.09 / 0.19 | 0.07 / 0.16 |
| … oracle units (the best any unit selector can do) | 1.00 / 1.00 | 0.99 / 1.00 | 0.99 / 1.00 |
| BM25's top unit overlaps the evidence | 0.47 | 0.39 | 0.16 |

- **BM25 finds 4–5× more of the evidence than random,** but well under half of it at the evidence's own size.
- **The query matters.** Without the previous answer, top-1 drops to 0.35 / 0.36 / 0.11. Without the previous question, ConvFinQA drops to 0.25: its follow-ups ("and in 2008?") name their subject only earlier.
- **QuAC is hard for lexical retrieval:** its questions are vague ("what happened next?"). There, "the sentence after the previous answer" found more (top-1 0.24, in an exploratory check on 300 conversations) than BM25.
- **What a miss costs:** the pointer check found a wrong span costs about what translating does. So partial coverage should still be worth having.

**The GPU test** (`recompute_retrieved`, 64 tokens against `hybrid_64`) is the next section.

## BM25 against recency on the GPU: `recompute_retrieved` (2026-12-01)

The test the offline numbers set up: rebuild the 64 document tokens BM25 ranks highest (`recompute_retrieved`), the same budget as `hybrid_64`, which rebuilds the last 64 tokens of the history.

**Setup.** The same pair, conversations and protocol as the evidence study: 3B → 8B, `primary_ridge_k8`, `src` rollout, resident shared prefix, dev split (60 ConvFinQA conversations / 163 turns, 30 CoQA / 387, 30 QuAC / 196), one dedicated A40, commit `b89bcc5`, clean tree, median of 5 timed repeats after 2 warmups. The anchors and `recompute_evidence` reproduce the evidence study's numbers exactly. `recompute_retrieved_dialogue` adds every earlier turn to BM25's tokens.

**Loss against `cold`, in points** (95% CI, resampling conversations; negative = better than `cold`):

| | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| translated | 12.3 [4.9, 19.4] | 5.6 [1.8, 9.5] | 5.6 [2.0, 8.8] |
| **hybrid_64** (recency, 64 tokens) | **2.5** [−2.0, 7.1] | **2.6** [0.1, 5.2] | 4.7 [1.2, 7.8] |
| **recompute_retrieved** (BM25, 64 tokens) | 7.4 [0.0, 14.9] | 3.3 [0.5, 6.1] | **3.1** [−0.9, 6.7] |
| recompute_evidence (annotations; the ceiling) | 3.1 [−4.6, 10.1] | −1.4 [−4.7, 2.1] | −4.5 [−8.6, −0.1] |
| recompute_dialogue | 3.1 [−0.7, 7.7] | 1.2 [−1.0, 3.4] | 4.2 [−0.0, 8.6] |
| retrieved + dialogue | 3.7 [0.0, 7.4] | 3.2 [1.2, 5.2] | 2.7 [−1.1, 6.6] |

KL to `cold`: `hybrid_64` 0.133 / 0.150 / 0.100; `recompute_retrieved` 0.446 / 0.182 / 0.137 (ConvFinQA / CoQA / QuAC).

**Paired by turn**, in points [95% CI] (positive = the second better), with the KL change (negative = the second closer to `cold`):

| | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| BM25 vs recency (`hybrid_64` → `recompute_retrieved`) | −4.9 [−13.3, 3.6]; KL **+0.314** | −0.7 [−3.0, 1.6]; KL **+0.032** | +1.6 [−1.9, 5.0]; KL **+0.037** |
| BM25 vs translating everything | +4.9 [0.0, 10.1]; KL 0.000 | +2.3 [−0.6, 5.6]; KL −0.070 | +2.6 [−0.6, 5.7]; KL −0.008 |
| evidence vs BM25 | **+4.3** [0.0, 8.9] | **+5.5** [3.5, 7.9] | **+8.2** [4.2, 11.8] |
| retrieved + dialogue vs dialogue | −0.6 [−4.5, 3.6] | −2.0 [−4.3, 0.1] | +1.5 [−1.5, 4.6] |

**What it shows.**
- **At equal cost, BM25 does not beat recency.** No score difference is significant, and BM25's KL is significantly worse on all three benchmarks. Recency stays the default.
- **On ConvFinQA, BM25's tokens barely move the distribution:** its KL equals plain `translated`'s (0.446). The offline ranking had ConvFinQA as BM25's best benchmark (top-1 0.47) and QuAC its worst (0.16), and the GPU reverses it. A likely reason: the last 64 tokens include the previous answer and the chat template's special tokens, which the rebuild study found worth 6 points on their own on ConvFinQA; a few table rows are not.
- **The ceiling is far above BM25.** The annotated evidence beats it by 4–8 points while rebuilding fewer tokens (2–5% of the history against 7–12%). Choosing the right part is worth a lot; lexical retrieval does not find it.
- **BM25 adds nothing to the dialogue.** `retrieved + dialogue` scores like `recompute_dialogue` alone.
- **TTFT is an upper bound for BM25** (1.05–1.56× `cold`), as for every scattered span: each is its own forward pass. Recency reads 0.62–0.75×.

**Is there anything for a per-turn router to learn?** `python -m kvroute.labels.headroom` (records only) compares the best single strategy per benchmark with an oracle that picks the best strategy on every turn. Score headroom, fixed minus oracle, in points [95% CI]:

| the oracle chooses by | candidates | ConvFinQA | CoQA | QuAC |
|---|---|---|---|---|
| KL | recency, BM25 | +2.5 [0.0, 5.2] | +0.9 [−0.8, 2.6] | +1.3 [−0.1, 3.2] |
| KL | recency, BM25, dialogue | +1.8 [−1.3, 4.9] | +0.1 [−1.7, 1.6] | +0.9 [−0.7, 2.8] |
| gold NLL (ΔNLL) | recency, BM25 | +3.1 [−1.9, 7.9] | **+3.9** [2.4, 5.3] | **+3.4** [1.1, 5.8] |

- **Choosing by KL, there is nothing to learn.** Recency wins 66–79% of turns and the score headroom is not significant.
- **Choosing by the gold answer's likelihood, there are 3–4 points** on CoQA and QuAC. That oracle reads the gold answer, so it is an upper bound: a router would have to predict, before answering, which strategy makes the right answer more likely, and KL is too weak a signal to get there.

**Caveats.** Dev split only, 30–60 conversations per benchmark; BM25 is untuned (query and budget fixed from the offline study). Reports: `archive/preliminary/results/retrieved_2026-12-01.{csv,json}` and `archive/preliminary/results/headroom_retrieved_{kl,dnll}.txt`. The records are on Audrey's laptop (`kvroute/data/retrieved_runpod_2026-12-01/`, with the logs).

**Next.** A learned evidence predictor (a cross-encoder or the target model's own attention to the question, rather than word overlap), and the RaReCache selector (`STUDY=rare`), which is query-blind, at the same budget.

## A ranker trained on the annotations, offline (2026-12-01)

BM25 ranks the document by word overlap. `kvroute/predict/evidence_model.py` ranks the same units (sentences, table rows) with a gradient-boosted classifier trained on the **train** split's annotations (CoQA rationales, QuAC answer spans, ConvFinQA `gold_inds`), one model per benchmark.
- **Inputs, all known before the answer:** BM25 against this question, the previous one, every question so far and the previous assistant message; the unit's place relative to the unit holding the previous answer and the one matching the previous question (same, next, a few after, before); its position, length, digits and numbers shared with the questions; how many content words the question has; the turn index.
- **No annotation of the scored conversation is read** (`tests/test_evidence_model.py` checks the features do not move when the annotation or the gold answers change).
- Scored on all of dev, against BM25 with the same query; gain = learned − BM25 [95% CI, resampling conversations]. Reports: `archive/preliminary/results/evidence_model_dev{,_noanswer}.{json,txt}`.

| previous gold answer in the input | ConvFinQA (1,841 turns) | CoQA (20,043) | QuAC (11,656) |
|---|---|---|---|
| top-1 unit hits the evidence: learned / BM25 | 0.84 / 0.47 | 0.54 / 0.39 | 0.31 / 0.16 |
| coverage at 1× the evidence's size: learned / BM25 | 0.81 / 0.43 | 0.55 / 0.40 | 0.33 / 0.18 |
| … gain | **+0.39** [0.36, 0.41] | **+0.14** [0.14, 0.15] | **+0.15** [0.14, 0.16] |
| coverage at 4×: learned / BM25 | 0.94 / 0.57 | 0.67 / 0.56 | 0.53 / 0.33 |
| **without** the previous answer: coverage at 1×, learned / BM25 | 0.77 / 0.34 | 0.47 / 0.37 | 0.21 / 0.14 |

- **It finds far more of the evidence than BM25 on every benchmark**, nearly twice as much on ConvFinQA and QuAC.
- **The previous answer matters most on QuAC** (0.33 → 0.21 without it), where the next span follows the last; ConvFinQA barely needs it.
- **Optimistic in one way:** offline, the previous answer is the gold one; on the GPU it is the 3B's own. The no-answer row is the floor.
- **QuAC's evidence is its answer**, so ranking it well is most of answering. Read QuAC as an upper bound.

**On the GPU** it was run beside RaReCache's selector at 20% of the history: see the next section.

## Selectors at 20% of the history: recency, BM25, the learned ranker and RaReCache (2026-12-01)

Every selector rebuilds the same budget, 20% of the history (`selector.fraction: 0.2`), and keeps the rest translated: `recompute_tail` (recency), `recompute_retrieved` (BM25), `recompute_predicted` (the ranker above, fitted on the pod) and `recompute_rare` (RaReCache, Sarkar et al. 2026, reimplemented in `translate/rare.py`; it reads only the translation). `recompute_evidence` rebuilds the annotated spans only, so it uses far less (2–5% of the history). `_dialogue` adds every earlier turn. A40, dev, 3B → 8B, src rollout; 60 ConvFinQA, 30 CoQA and 30 QuAC conversations. Loss = cold accuracy − condition accuracy, in points [95% CI, resampling conversations].

| condition | rebuilt (%) | ConvFinQA loss | CoQA loss | QuAC loss | KL (CFQ / CoQA / QuAC) |
|---|---|---|---|---|---|
| translated | 0 | 12.3 [4.9, 19.4] | 5.6 [1.8, 9.5] | 5.6 [2.0, 8.8] | 0.45 / 0.25 / 0.14 |
| recency (`tail`) | 18 | **1.2** [−3.5, 6.0] | 3.8 [1.6, 6.5] | 2.7 [−0.6, 5.8] | **0.13 / 0.13 / 0.08** |
| BM25 (`retrieved`) | 18 | 6.7 [−0.6, 13.5] | 1.9 [−0.7, 4.6] | **1.7** [−1.2, 4.6] | 0.43 / 0.17 / 0.12 |
| learned ranker (`predicted`) | 18 | 3.7 [−3.2, 9.9] | **0.9** [−2.1, 4.1] | 4.8 [1.5, 8.2] | 0.35 / 0.18 / 0.12 |
| RaReCache (`rare`) | 18 | 2.5 [−1.9, 6.8] | 1.4 [−1.5, 4.1] | 3.3 [−0.1, 6.6] | 0.14 / 0.16 / 0.10 |
| annotated evidence | 5 / 2 / 2 | 3.1 [−4.6, 10.1] | −1.4 [−4.7, 2.1] | −4.5 [−8.6, −0.1] | 0.38 / 0.19 / 0.12 |
| ranker + dialogue | 25 / 45 / 38 | 1.2 | 0.0 | 2.6 | 0.06 / 0.09 / 0.06 |
| RaReCache + dialogue | 23 / 40 / 34 | 1.2 | 1.5 | 1.6 | 0.04 / 0.11 / 0.06 |

Cold accuracy: 57.7 / 66.7 / 40.1. Paired by turn, score gain of b over a [95% CI]:

| b vs a | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| ranker vs recency | −2.5 [−9.2, 5.1] | +2.9 [−1.0, 6.7] | −2.1 [−5.3, 0.8] |
| RaReCache vs recency | −1.2 [−6.9, 4.8] | +2.5 [−0.2, 5.2] | −0.6 [−3.8, 2.7] |
| ranker vs RaReCache | −1.2 [−7.8, 5.7] | +0.5 [−2.9, 3.6] | −1.5 [−5.1, 1.6] |
| ranker vs BM25 | +3.1 [−1.1, 7.6] | +1.0 [−1.0, 3.0] | **−3.1** [−6.0, −0.6] |
| evidence (2–5%) vs ranker (18%) | +0.6 [−3.2, 4.8] | **+2.8** [0.7, 5.1] | **+7.9** [3.7, 12.2] |
| evidence vs RaReCache | −0.6 [−7.8, 6.5] | **+3.3** [0.5, 5.9] | **+9.2** [4.5, 14.0] |

- **At 20%, no selector beats recency on accuracy.** Every one closes most of the translation loss, and none of the paired differences against recency is significant. On KL recency is the best on all three; the ranker's KL is significantly worse than recency's on all three (+0.22 / +0.05 / +0.04), RaReCache's on CoQA and QuAC (+0.03 / +0.03).
- **The ranker ties RaReCache.** Better offline at finding the evidence than BM25 (previous section) does not turn into accuracy here; on QuAC it is significantly worse than BM25.
- **The annotated evidence, at a tenth of the budget, still beats every selector at 18%** on CoQA and QuAC (by 3–9 points against the ranker and RaReCache). So the exact spans are worth more than a large budget around them, and the ranker, which covers 0.55 / 0.33 of that evidence offline, does not recover it. Why a superset of most of the evidence does worse than the evidence alone is not yet explained; the pointer analysis (exact text pulls the answer to itself) suggests rebuilding many non-evidence spans exactly also pulls the answer toward them. A hypothesis, not tested.
- **Adding the dialogue makes the choice moot.** Every `_dialogue` union is within ~2.6 points of cold with KL 0.04–0.09, at 23–45% rebuilt.
- **Per-turn headroom** (`archive/preliminary/results/headroom_rare20_{kl,dnll}.txt`, candidates tail, rare, predicted, retrieved): choosing by KL, the best fixed strategy is recency on all three benchmarks, and the oracle's score headroom is +1.8 [−1.4, 5.3] / **+2.5** [0.2, 4.8] / −1.3 [−4.5, 1.8]. Choosing by gold ΔNLL (an upper bound, it reads the answer): +4.3 / **+5.2** [3.2, 7.3] / +2.7. So a per-turn choice between selectors is worth at most a few points, mainly on CoQA.
- **TTFT from this run is not a result.** It rebuilt span by span (one forward pass per span), so scattered selections read 1.2–1.8× cold (ranker, BM25) and 14–20× cold (RaReCache, which picks single tokens). The single-pass timing is in the next section.
- **Our RaReCache reimplementation differs from the paper in one check:** the overlap of its top 30% between layers 8 and 24 is 0.46 against the paper's 0.87 (`rb_rare_check.log`, ConvFinQA). It puts none of its budget on chat special tokens (2.1% of the history). Treat `recompute_rare` as "RaReCache as we read the paper", not their numbers.
- **RaReCache's selection time was overstated until 2026-12-03, and so is every RaReCache TTFT that includes it** (the `test20` run's 1.14–1.21× cold, selection 48–77 ms). Our scorer re-ran the map to get its content-space predictions, and the timer charged that second pass to selection: about one more translation. The paper scores the predictions the map already produced, at the cost of one d×r projection per layer and side (Sec. 3.2; it reports 17 ms optimised, 70 ms unoptimised, at 2,048 tokens). `translate.rare.scores` now charges only the scoring (`tests/test_rare.py`). The `sweep*` studies measure it; until then quote no RaReCache TTFT with selection. Without selection every 20% selector costs the same in one pass (next section).
- **Against the paper's own numbers** (Sarkar et al., Table 1 and Table 5): at 20–30% they close 79–98% of the translated → target gap on GSM8K and 44% on MMLU-Redux; on the same Llama 3B → 8B pair, GSM8K 81.7 → 85.7 against the 8B's 85.8 at 20%. Ours at 20% closes 80 / 75 / 41% on dev (ConvFinQA / CoQA / QuAC), inside that range, and 50 / ~70 / 17% on test. Their tasks are single-turn (GSM8K, MMLU-Redux, ARC, LongBench-E) and their map and basis are calibrated per task; ours are one UltraChat calibration for every benchmark, our best guess for the 0.46 overlap. They report no recency baseline.

**Caveats.** Dev only; 30–60 conversations per benchmark; one seed. Evidence turns: 163 / 378 / 162 (turns without annotations are dropped). Reports: `archive/preliminary/results/rare20_2026-12-01.{csv,json}`, `archive/preliminary/results/headroom_rare20_{kl,dnll}.txt`, `archive/preliminary/results/evidence_model_dev_pod.txt` (the ranker's offline check, refit on the pod with sklearn 1.9.1; it matches the laptop's to two decimals). The records and logs are on Audrey's laptop (`kvroute/data/rare20_runpod_2026-12-01/`).

## Time to first token at 20%, rebuilt in one pass (2026-12-02)

`labels_rare20_onepass_*` rebuild every selection in **one** forward pass of the target (`rebuild.single_pass: true`; `LabelRunner.rebuild_one_pass`): the selected history positions and the prompt go through together, under an additive mask that lets each attend to the translated positions before it and to the rebuilt ones at or before it, then the new KV is scattered back into place. It is the same cache as rebuilding span by span (`tests/test_labels.py`). A40, dev, 3B → 8B, the first 20 ConvFinQA and 10 each of CoQA and QuAC conversations of the rare20 run, timings the median of 5 after 2 warmup.

**Quality matches the span-by-span run.** On all 1,831 matching records, 95–98% of outputs are identical, the median |ΔKL| is 0.001–0.003 (the bf16 noise floor) and the mean score difference is under 0.01. So the rare20 accuracy above stands, and these timings belong to it. (This subset's own accuracy table, in `archive/preliminary/results/rare20_onepass_2026-12-02.*`, is noisier than rare20's; quote rare20's.)

TTFT / cold, median per-turn ratio, and the median parts in ms (ConvFinQA, median history 908 tokens):

| condition | ConvFinQA | CoQA | QuAC | ConvFinQA ms: translate + prefill |
|---|---|---|---|---|
| cold | 1.00 | 1.00 | 1.00 | 0 + 173 |
| translated | 0.62 | 0.72 | 0.60 | 65 + 40 |
| annotated evidence (2–6%) | 0.64 | 0.75 | 0.63 | 65 + 46 |
| recency, BM25, ranker, RaReCache (18%) | **0.74** | **0.81** | **0.74** | 66 + 61 |

- **In one pass, every selector costs the same as recency** (128.6 ms on ConvFinQA for all four, to the tenth of a millisecond): what is rebuilt costs the same as long as the count is the same. Span by span, RaReCache's scattered single tokens had read 14–20× cold.
- **Selection is NOT in these times** (corrected 2026-12-02). `segment_spans` memoises the chosen spans per turn: the first warm-up repeat computes them and the five timed repeats reuse them. The ~1–2 ms in `ttft − translate − prefill` is the first decode step and overhead, not selection. BM25, the trees and RaReCache's score (a second pass of the map) are still to be timed on their own; recency costs nothing to choose.
- **Translation is now the larger part:** 48–68 ms, more than the 40–61 ms of prefill it saves over. The 18% rebuild adds only ~20 ms over `translated`. A faster translator (fewer bytes moved, fused per layer) is where the remaining time is.
- **The saving grows with history length,** and these histories are short (600–930 tokens): cold here is 120–185 ms.

Report: `archive/preliminary/results/rare20_onepass_2026-12-02.{csv,json}`. The records are on Audrey's laptop (`kvroute/data/onepass_runpod_2026-12-02/`).

## Rankers that read the words: predictors #2 and #3, offline (2026-12-02)

The trees above rank a document's units from BM25 scores and positions; they never read the words. `kvroute/predict/evidence_neural.py` adds two rankers that do (predictors #2 and #3) and scores them the same way, against the same annotations.
- **#2: the trees with two more feature groups per unit.** The cosine between a sentence embedding of the unit and of the query (`BAAI/bge-small-en-v1.5`), and a zero-shot cross-encoder's relevance score (`cross-encoder/ms-marco-MiniLM-L-6-v2`). Each enters as its raw value, its distance below the turn's best unit, and its rank within the turn.
- **#3: that cross-encoder fine-tuned on the train annotations,** one per benchmark, reading the previous question, the previous answer and this question against the unit. 2 epochs, every evidence unit plus 8 random other units of the same turn. It is ranked on its own, and also given to the trees as a feature.
- **The train split is cut in two** by a hash of the conversation id. Part A (up to 1,500 conversations; 1,040 on ConvFinQA) fine-tunes the cross-encoder, and part B (1,000 conversations) fits every set of trees. So the trees only see the cross-encoder's scores on conversations it did not train on. The paired baseline is therefore #1's features fit on part B; #1 fit on all of train is shown beside it.
- **Inputs are known before the answer,** with the previous turn's gold answer standing in for the model's own, as in the section above (`tests/test_evidence_neural.py` checks the queries do not move when the annotation or the gold answers change).
- Scored on all of dev. Coverage is the share of the evidence's characters found at a budget equal to the evidence's own size. Gain is against the part-B trees [95% CI, resampling conversations]. Run on a laptop (Apple M3 Pro, MPS), commit `90a9b2a`, clean tree. Report: `archive/preliminary/results/evidence_neural_dev.{json,txt}`.

| coverage at 1× the evidence's size | ConvFinQA (1,841 turns) | CoQA (20,043) | QuAC (11,656) |
|---|---|---|---|
| BM25 | 0.430 | 0.403 | 0.180 |
| dense retriever, zero-shot | 0.509 | 0.444 | 0.179 |
| cross-encoder, zero-shot | 0.458 | 0.505 | 0.192 |
| #1 trees, all of train | 0.816 | 0.548 | 0.333 |
| #1 trees, part B (the baseline) | 0.784 | 0.540 | 0.319 |
| #2 trees + dense + zero-shot cross-encoder | 0.799 | 0.678 | 0.357 |
| … gain | +0.015 [0.001, 0.029] | **+0.137** [0.130, 0.144] | +0.039 [0.031, 0.046] |
| #3 fine-tuned cross-encoder alone | 0.782 | 0.745 | 0.338 |
| … gain | −0.002 [−0.022, 0.020] | **+0.205** [0.197, 0.213] | +0.020 [0.009, 0.031] |
| **#3 inside the trees** (with the dense features) | **0.840** | **0.759** | **0.418** |
| … gain | **+0.056** [0.040, 0.074] | **+0.219** [0.211, 0.227] | **+0.100** [0.091, 0.108] |
| top-1 unit hits the evidence: part-B trees / #3 inside the trees | 0.814 / 0.877 | 0.534 / 0.760 | 0.300 / 0.402 |
| coverage at 4×: part-B trees / #3 inside the trees | 0.920 / 0.951 | 0.662 / 0.843 | 0.505 / 0.619 |

- **Reading the words helps most on CoQA.** Coverage rises from 0.54 to 0.76, and the fine-tuned cross-encoder alone reaches 0.745. CoQA's questions paraphrase the passage, which word overlap cannot match.
- **ConvFinQA and QuAC need both kinds of signal.** Alone, the fine-tuned cross-encoder only ties the trees there (−0.002 and +0.020). Inside the trees it gains 5.6 and 10.0 points. The trees' features say where the conversation is in the document; the cross-encoder says what the question means.
- **Without fine-tuning (#2) the gain is mostly CoQA's** (+0.137, against +0.015 and +0.039).
- **#3 inside the trees also scores above #1 fit on all of train** (0.840 / 0.759 / 0.418 against 0.816 / 0.548 / 0.333), although its trees were fit on 1,000 conversations per benchmark. No interval was computed for that comparison.

**Caveats**
- **Offline only.** This is coverage of the annotations, not answer quality. Neither ranker is a `recompute_*` condition yet, so nothing here has run on the GPU.
- **The previous answer is the gold one** in every row, so all rows are optimistic in the same way. No no-answer run was made for these rankers.
- **QuAC's evidence is its answer:** read QuAC as an upper bound.
- **Small training sets.** The cut halves the data and the caps reduce it further. Cross-fitting over all of train would use everything.
- **Serving cost is not measured.** The cross-encoder scores every unit of the document each turn (a median of 14 to 29 units). On the laptop it scored 2,000 to 4,000 pairs per second, but that must be timed on the GPU and added to time to first token.
- **The fine-tuned models are not in the repo** (`kvroute/data/predict/neural/`, on Wency's laptop). The fine-tune is seeded; MPS and CUDA may not agree to the last digit.

**Next.** Put "#3 inside the trees" on the GPU as a `recompute_*` condition at the same budget as the other selectors, with the cross-encoder fitted on the pod as `evidence_model` is.

## Rankers that read the 3B's attention: predictors #4 and #5, offline (2026-12-02)

The trees above rank a document's units from BM25 scores and positions. At switch time the 3B holds an exact cache of the history, so it can read this turn's question cheaply; `kvroute/predict/evidence_3b.py` records what it sees, and `kvroute/predict/evidence_3b_eval.py` turns that into rankers (predictors #4 and #5), scored the same way against the same annotations. Design: `docs/superpowers/specs/2026-12-01-evidence-3b-probe-design.md` (branch `evidence-3b-probe`).
- **One 3B pass per conversation** (Llama-3.2-3B-Instruct) over the gold history: the system message with the document, then every question and its gold answer, except the last answer. The model is causal, so question t never sees its own answer (`tests/test_evidence_3b.py` checks that changing that answer, or anything later, leaves turn t's features unchanged).
- **#4: the 3B's attention.** For each turn and unit, question t's attention mass on the unit, for each of the 28 × 24 decoder layers and heads, on document tokens only, so sinks and template tokens are never scored. Ranked zero-shot (the mean over layers and heads), and by a logistic regression over the 672 log masses, trained on the annotations ("learned heads").
- **#5: the 3B's hidden states.** A logistic regression over PCA-projected question × unit hidden states at `hidden_states` 14 and 21, plus their cosine.
- **Both inside the trees:** the trees' features plus the zero-shot score, #4 and #5, with #4 and #5 given out-of-fold on train (5 folds grouped by conversation).
- **Training data:** a seeded sample of 400 train conversations per benchmark fits every ranker here. The paired baseline is therefore #1's features fit on that sample; #1 fit on all of train is shown beside it and reproduces the section above.
- **Inputs are known before the answer,** with the previous turn's gold answer standing in for the model's own, as above.
- Scored on all of dev. Coverage is the share of the evidence's characters found at a budget equal to the evidence's own size. Gain is against the sample's trees [95% CI, resampling conversations]. Extraction on a dedicated A40 (Runpod), bf16, eager attention, transformers 5.22.2, commit `3739036`, clean tree: 5,626 conversations in 21 minutes, none skipped, every file from that commit and config. The chat template's date is pinned ("26 Jul 2024"), so renderings never depend on the day. Evaluation on a laptop (Apple M2 Pro, CPU). Report: `archive/preliminary/results/evidence_3b_dev.{json,txt}`.

| coverage at 1× the evidence's size | ConvFinQA (1,841 turns) | CoQA (20,043) | QuAC (11,656) |
|---|---|---|---|
| BM25 | 0.430 | 0.403 | 0.180 |
| #1 trees, all of train | 0.816 | 0.548 | 0.333 |
| #1 trees, 400-conversation sample (the baseline) | 0.766 | 0.535 | 0.303 |
| #4 3B attention, zero-shot | 0.267 | 0.788 | 0.390 |
| … gain | −0.499 [−0.533, −0.465] | **+0.253** [0.243, 0.261] | +0.087 [0.076, 0.098] |
| #4 3B attention, learned heads | 0.809 | 0.857 | 0.498 |
| … gain | +0.043 [0.019, 0.066] | **+0.322** [0.312, 0.330] | **+0.195** [0.184, 0.206] |
| #5 3B hidden states | 0.626 | 0.733 | 0.396 |
| … gain | −0.141 [−0.167, −0.114] | **+0.198** [0.188, 0.207] | +0.093 [0.081, 0.104] |
| **#4 and #5 inside the trees** | **0.852** | **0.857** | **0.511** |
| … gain | **+0.086** [0.069, 0.103] | **+0.322** [0.313, 0.331] | **+0.209** [0.198, 0.219] |
| … gain over #1 fit on all of train | +0.036 [0.020, 0.053] | **+0.310** [0.300, 0.318] | **+0.178** [0.168, 0.189] |
| top-1 unit hits the evidence: sample trees / #4 and #5 inside the trees | 0.795 / 0.903 | 0.529 / 0.859 | 0.286 / 0.491 |
| coverage at 4×: sample trees / #4 and #5 inside the trees | 0.911 / 0.946 | 0.656 / 0.914 | 0.495 / 0.692 |

- **Where the 3B looks finds the evidence best on CoQA.** Coverage rises from 0.55 to 0.86, and the top unit hits the rationale on 86% of turns against 53%. Untrained attention alone reaches 0.79.
- **The learned heads carry it.** Alone they beat the trees on all three benchmarks. Raw attention fails on ConvFinQA (0.27), whose evidence is coarse (FinQA's `gold_inds`, shared by a chain's turns) and often numeric table rows; the learned heads fix that (0.81).
- **The hidden states (#5) are weaker than attention everywhere,** and below the trees on ConvFinQA.
- **Inside the trees, ConvFinQA gains a little more** (0.852 against 0.809 for the heads alone); CoQA and QuAC gain nothing over the heads alone. The trees say where the conversation is in the document; the attention says what the question is about.
- **The useful heads sit in decoder layers 12–15 on all three benchmarks,** several shared (L12H1, L12H3, L15H18 and L15H22 rank high on two or three). These are the source model's heads choosing positions for the target to rebuild. RaReCache argues attention fails as a cross-model selector because of sink and template tokens; restricted to document tokens, it works offline.
- **Against predictors #2 and #3** (Wency's section, branch `predictors-dense-xenc`, scored on the same dev turns): #3 inside the trees reaches 0.840 / 0.759 / 0.418. #4 and #5 inside the trees reach 0.852 / 0.857 / 0.511 with less training data (400 conversations per benchmark against 1,000–1,500). No interval was computed across the two runs.

**Caveats**
- **Offline only.** This is coverage of the annotations, not answer quality. At 20% of the history Audrey's trees did not beat recency on the GPU, so better coverage has not yet turned into accuracy. None of these rankers is a `recompute_*` condition yet.
- **The previous answer is the gold one** in every row, and so is the rest of the history the 3B reads. At serving time the history holds the 3B's own answers.
- **QuAC's evidence is its answer:** read QuAC as an upper bound.
- **Small training sets:** 400 conversations per benchmark for every fitted ranker.
- **Intervals are conditional on the fitted models.** They resample dev conversations, not the train sample or the fits. One seed. #5's PCA is fitted on all of the sample, including the folds its out-of-fold scores are taken on (unsupervised, so no labels leak).
- **Serving cost is not measured.** It is one 3B prefill of the question's tokens on the 3B's exact cache, plus a logistic regression, and must be timed on the GPU and added to time to first token.
- **The features are not in the repo** (`kvroute/data/evidence_3b/`, about 3.4 GB, on Katherine's laptop). The extraction is deterministic up to GPU arithmetic, and re-running it takes 21 minutes on an A40.

**Next.** Put #4 inside the trees on the GPU as a `recompute_*` condition, beside recency, the trees, RaReCache and BM25, at 5%, 10% and 20% of the history, with a split variant (the last 64 tokens plus the 3B's top units), and with the 3B's question prefill timed into time to first token. (Done at 5% and 20%: next section.)

## The 3B's attention as a selector on the GPU: `recompute_attn` at 5% and 20% (2026-12-02)

`recompute_attn` runs the ranker of the previous section live: at switch time the 3B recomputes the question's attention rows from its own exact cache (`attn_rows`), the learned heads plus the trees (`predict/attn_ranker.py`, fitted on the pod from the 400-conversation train sample) rank the history's units, and the target rebuilds the top units in one pass (`rebuild.single_pass: true`) on top of the translated cache. Beside it, at the same budget: `recompute_tail` (recency) and `recompute_predicted` (the trees). At 5% also `recompute_evidence` (the annotated spans, as a ceiling). Studies `attn05` and `attn20`: A40, dev, 3B → 8B, src rollout, 60 ConvFinQA, 30 CoQA and 30 QuAC conversations (the same as rare20), commit `7aad0d5`, clean tree, the chat template's date pinned. **Every selector's own compute is inside TTFT** (`timing.include_selector: true`, `features.selector_ms`). Timings are the median of 5 after 2 warmup. Loss = cold accuracy − condition accuracy, in points [95% CI, resampling conversations]. 0 skips, except `recompute_evidence` on the 9 CoQA and 34 QuAC turns that have no annotation.

| condition | rebuilt (%) | ConvFinQA loss | CoQA loss | QuAC loss | KL (CFQ / CoQA / QuAC) | TTFT / cold (CFQ / CoQA / QuAC) |
|---|---|---|---|---|---|---|
| translated | 0 | 12.3 [4.9, 19.4] | 5.6 [1.8, 9.5] | 5.6 [2.0, 8.8] | 0.45 / 0.25 / 0.14 | 0.60 / 0.72 / 0.61 |
| **5%** recency (`tail`) | 4.5 | 3.7 [0.0, 7.6] | 3.7 [0.5, 7.0] | 5.5 [2.0, 8.6] | **0.15** / **0.18** / **0.11** | 0.64 / 0.77 / 0.65 |
| 5% trees (`predicted`) | 4.5 | 4.3 [−2.6, 10.4] | 4.0 [0.1, 7.9] | 4.0 [0.1, 7.8] | 0.40 / 0.23 / 0.13 | 0.68 / 0.82 / 0.68 |
| 5% 3B attention (`attn`) | 4.5 | **3.1** [−3.7, 9.0] | **2.2** [−1.3, 5.8] | **2.9** [−0.8, 6.9] | 0.39 / 0.22 / 0.12 | 0.88 / 1.12 / 0.89 |
| 5% annotated evidence | 5 / 2 / 2 | 2.5 [−5.2, 9.6] | −1.5 [−4.9, 2.0] | −4.4 [−8.6, 0.0] | 0.38 / 0.19 / 0.12 | 0.64 / 0.75 / 0.64 |
| **20%** recency (`tail`) | 18 | **1.2** [−3.1, 5.4] | 3.6 [1.4, 6.0] | **3.7** [−0.1, 7.7] | **0.13** / **0.13** / **0.08** | 0.74 / 0.81 / 0.74 |
| 20% trees (`predicted`) | 18 | 4.3 [−2.4, 10.6] | **1.1** [−1.8, 4.2] | 5.2 [2.1, 8.4] | 0.35 / 0.18 / 0.12 | 0.77 / 0.85 / 0.77 |
| 20% 3B attention (`attn`) | 18 | 6.1 [0.0, 12.3] | 1.6 [−0.6, 3.8] | 4.0 [0.2, 8.0] | 0.34 / **0.13** / 0.09 | 0.97 / 1.15 / 0.98 |

Cold accuracy: 57.7 / 66.7 / 40.1; `translated` and `cold` are identical in the two studies and match rare20. Paired by turn, score gain of b over a [95% CI]:

| b vs a | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| 5%: attn vs recency | +0.6 [−6.1, 7.5] | +1.5 [−1.5, 4.7] | +2.5 [−2.0, 6.5] |
| 5%: attn vs trees | +1.2 [−1.8, 4.0] | +1.8 [−0.2, 3.8] | +1.0 [−2.5, 4.7] |
| 5%: attn vs translated | **+9.2** [4.0, 14.1] | **+3.4** [1.0, 6.1] | +2.7 [−1.6, 6.6] |
| 5%: evidence vs attn | +0.6 [−2.6, 4.0] | **+4.3** [2.0, 7.0] | **+4.9** [1.3, 8.5] |
| 20%: attn vs recency | −4.9 [−11.9, 2.5] | +2.1 [−1.3, 5.5] | −0.3 [−5.3, 4.7] |
| 20%: attn vs trees | −1.8 [−5.1, 1.3] | −0.5 [−2.2, 1.5] | +1.2 [−1.5, 4.0] |
| 20%: attn vs translated | **+6.1** [0.6, 11.9] | **+4.0** [0.4, 8.0] | +1.6 [−2.0, 4.8] |

Median parts of TTFT, ms (ConvFinQA / CoQA / QuAC):

| | cold | translated | recency 5% / 20% | attn 5% / 20% |
|---|---|---|---|---|
| TTFT | 196 / 117 / 186 | 118 / 84 / 109 | 127 / 90 / 118 · 145 / 93 / 128 | 171 / 131 / 162 · 190 / 135 / 172 |
| of which the selector's own compute | — | — | 0 | 44 / 41 / 44 (both budgets) |

- **The offline gain does not become a handoff gain.** At 5% the 3B's attention has the smallest loss of the three deployable selectors on all three benchmarks, but none of its differences from recency or the trees is significant. At 20% it is behind recency on ConvFinQA (−4.9) and QuAC, also not significantly. It recovers a significant part of the translation loss on ConvFinQA and CoQA at both budgets.
- **A larger budget does not help it.** From 5% to 20%, recency's ConvFinQA loss falls from 3.7 to 1.2; attention's rises from 3.1 to 6.1 (intervals overlap). Recency also has the lowest KL at both budgets on every benchmark (attention ties it on CoQA at 20%). So whatever the attention ranks below its top units does not help, which fits the previous section's result that only the exact evidence beats recency.
- **The evidence is still the ceiling.** At 5%, rebuilding only the annotated spans beats attention by 4–5 points on CoQA and QuAC, so the 3B's top units, which offline cover about 0.86 / 0.5 of the evidence (CoQA / QuAC), are not the spans that matter, or not enough of them.
- **The selector costs more time than it saves.** Recomputing the question's attention rows and scoring the units costs 41–44 ms per turn, the same at both budgets. On these short histories (cold 117–196 ms) that takes attention's TTFT to 0.88–0.98 of cold, and above cold on CoQA (1.12 / 1.15); recency is at 0.64–0.81. The trees' own compute is 5–6 ms. The whole first selection, boundaries and cache copies included (`features.selection_total_ms`, not in TTFT), is 86–138 ms for attention, so the 41–44 ms is what an implementation that reuses the 3B's state would pay, not more.
- **Verdict for Phase 1:** at these budgets and history lengths the 3B's attention is not worth its time against recency. It would need longer histories (where cold grows and the selector's cost does not) or a cheaper reading of the question (fewer layers: the useful heads are in layers 12–15) to pay.

**Caveats.** Dev only; 30–60 conversations per benchmark; one seed. The ranker is trained on features from the **gold** history; here the history holds the 3B's own answers (src rollout), so its inputs are shifted from training. TTFT is from one dedicated A40, short histories (600–930 tokens median). `recompute_evidence` reads the annotations and is a ceiling, not a selector. Reports: `archive/preliminary/results/attn05_2026-12-02.{csv,json}`, `archive/preliminary/results/attn20_2026-12-02.{csv,json}` (written on a laptop from the records; the pod's own `attn05/attn20.{csv,json}` match). The records, the fitted ranker and the logs are on Katherine's laptop (`~/attn_results/`, also as `rebuild_results.tgz`); attn05's per-step logs were overwritten by attn20's on the pod (its records, report and run log are complete).

## Splitting the 20% budget, and choosing a selector per turn (2026-12-02)

predictor #8 and #9 (Ben). `recompute_split<P>` spends the same 20% budget in three parts: first every chat-template special token in the history (`<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>`, which the translator handles worst), then P% of the budget on the most recent tokens, then the learned ranker's units, with recency filling any remainder. `split0` is the special tokens plus the ranker; `split25` and `split50` add recency. They run against `tail` (recency) and `predicted` (the ranker), all rebuilt in one forward pass. Same 120 dev conversations as the 20% section above (60 ConvFinQA, 30 CoQA, 30 QuAC), A40, 3B → 8B, src rollout, timings the median of 5 after 2 warmup. Loss = cold accuracy − condition accuracy, in points [95% CI, resampling conversations].

| condition | rebuilt (%) | ConvFinQA loss | CoQA loss | QuAC loss | KL (CFQ / CoQA / QuAC) |
|---|---|---|---|---|---|
| translated | 0 | 12.3 [4.9, 19.4] | 5.6 [1.8, 9.5] | 5.6 [2.0, 8.8] | 0.446 / 0.251 / 0.144 |
| special tokens only (`special`) | 1.5 / 7.9 / 2.7 | 6.1 [−0.6, 12.3] | 4.1 [0.5, 7.8] | 4.7 [0.9, 8.4] | 0.317 / 0.179 / 0.094 |
| recency (`tail`) | 18 | **1.2** [−3.1, 5.4] | 3.6 [1.4, 6.0] | 3.7 [−0.1, 7.7] | 0.133 / 0.132 / 0.078 |
| learned ranker (`predicted`) | 18 | 4.3 [−2.4, 10.6] | 1.1 [−1.8, 4.2] | 5.2 [2.1, 8.4] | 0.350 / 0.182 / 0.118 |
| special + ranker (`split0`) | 18 | 5.5 [−1.3, 12.2] | **1.0** [−1.5, 3.3] | 3.8 [−0.4, 8.3] | 0.245 / 0.158 / 0.094 |
| special + 25% recency + ranker (`split25`) | 18 | 3.7 [0.6, 7.1] | 2.4 [0.5, 4.5] | 4.4 [0.1, 8.7] | **0.069 / 0.125** / 0.071 |
| special + 50% recency + ranker (`split50`) | 18 | 4.3 [1.2, 7.9] | 4.0 [1.8, 6.5] | **2.8** [−1.3, 7.0] | 0.077 / 0.127 / **0.069** |

Cold accuracy: 57.7 / 66.7 / 40.1. TTFT / cold (median per-turn ratio): 0.74 / 0.81 / 0.75 for every 18% condition, 0.62 / 0.79 / 0.65 for `special`, 0.60 / 0.73 / 0.61 for `translated`. Paired by turn, score gain of b over a, then KL change (negative = b closer to cold) [95% CI]:

| b vs a | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| split25 vs recency | −2.5 [−7.2, 1.9]; KL **−0.064** [−0.114, −0.014] | +1.3 [−1.3, 3.7]; KL −0.007 [−0.025, 0.013] | −0.6 [−3.9, 2.3]; KL −0.007 [−0.021, 0.006] |
| split50 vs recency | −3.1 [−7.4, 1.3]; KL **−0.055** [−0.107, −0.004] | −0.4 [−2.6, 1.5]; KL −0.005 [−0.020, 0.010] | +0.9 [−2.0, 3.7]; KL −0.009 [−0.022, 0.001] |
| split0 vs ranker | −1.2 [−6.6, 3.9]; KL **−0.106** [−0.203, −0.041] | +0.1 [−2.0, 2.3]; KL −0.024 [−0.054, 0.010] | +1.4 [−1.8, 4.7]; KL **−0.024** [−0.036, −0.014] |
| split25 vs ranker | +0.6 [−7.0, 7.8]; KL **−0.282** [−0.415, −0.181] | −1.3 [−5.0, 2.0]; KL **−0.057** [−0.092, −0.024] | +0.8 [−2.3, 3.9]; KL **−0.046** [−0.060, −0.033] |
| ranker vs recency | −3.1 [−10.0, 4.5]; KL **+0.218** [0.108, 0.365] | +2.6 [−1.3, 6.4]; KL **+0.050** [0.009, 0.093] | −1.5 [−4.9, 2.1]; KL **+0.040** [0.017, 0.061] |
| special vs translated | **+6.1** [0.0, 11.4]; KL **−0.129** [−0.221, −0.067] | +1.5 [−0.8, 4.0]; KL **−0.072** [−0.104, −0.043] | +1.0 [−1.7, 3.6]; KL **−0.050** [−0.064, −0.037] |

- **No split beats recency on accuracy.** None of the paired score differences against recency or the ranker is significant, on any benchmark. The best selector by accuracy differs on each benchmark (recency, `split0`, `split50`), within each other's intervals.
- **`split25` and `split50` have the lowest KL of any 20% selector:** half of recency's on ConvFinQA (significant), and level with it on CoQA and QuAC. Both are also below the four selectors of the 20% section, RaReCache included (0.137 / 0.163 / 0.103 there; not paired, as those records are on Audrey's laptop, but the turns are the same and `cold` / `translated` reproduce byte for byte across runs, see below).
- **The special tokens explain about half of the ranker's KL gap to recency.** Putting them first (`split0` vs the ranker alone) closes 48% / 48% / 60% of that gap, at no cost in accuracy. Recency's other advantage is the last answer and question, which `split25` adds back.
- **KL and accuracy disagree on ConvFinQA.** `split25` has half recency's KL but a loss of 3.7 [0.6, 7.1] against recency's 1.2; the paired difference (−2.5 [−7.2, 1.9]) is not significant, so the run cannot tell which signal to trust here. On a binary-scored benchmark at 163 turns, one point is 1.6 turns.
- **The special tokens alone** (1.5% of ConvFinQA's history) gain **+6.1** points over `translated` for 2% more of cold's TTFT (0.62× against 0.60×), the same number as the 2026-11-30 run, now timed in one pass.

**The one-pass rebuild, checked against the span-by-span runs** (a per-turn join on benchmark, conversation, turn and condition):
- `cold`, `nohist` and `translated` give **byte-identical outputs and KL** to the 2026-11-30 run on every one of the 746 turns, on a different pod two days later.
- `recompute_special` rebuilds the same number of tokens on every turn as the 2026-11-30 span-by-span run. 97–99% of outputs are identical; the median |ΔKL| is 0.001–0.004 (95th percentile 0.012–0.024, or 14–19% of that turn's own KL: bf16 rounding grows on the turns that are already far from cold); mean KL agrees to three decimals and mean accuracy to under a point (0.0 / −0.4 / +0.6). Its TTFT falls from 450 / 1,124 / 720 ms to **123 / 93 / 114 ms**: scattered special tokens cost one forward pass each span by span.
- `tail` and `predicted` match the 20% section's span-by-span run to three decimals of mean KL on all three benchmarks, and to within a point of loss (QuAC recency 2.7 there, 3.7 here: two turns' worth of F1). The ranker refit on this pod scores exactly as Audrey's did (`archive/preliminary/results/evidence_model_dev_pod.txt`, same scikit-learn 1.9.1 and seed).

**A per-turn router choosing among the five** (#9, `python -m kvroute.predict.selector_router`, CPU, from the records). For each candidate it regresses the outcome relative to `recency` (score drop, KL, or gold ΔNLL) on pre-answer inputs (the cheap features and the tail probe), picks the predicted best per turn, and is scored by 5-fold cross-validation grouped by conversation, against the best fixed selector chosen on the same training folds and against the oracle.

| target | model | router vs fixed, on its target (CFQ / CoQA / QuAC) | oracle vs fixed, score (points) |
|---|---|---|---|
| score drop | ridge / trees | n.s. on all six | +14.7 / +7.4 / +11.1 |
| KL | ridge | **better** on ConvFinQA (+0.014 [0.001, 0.036]), n.s. on CoQA, **worse** on QuAC (−0.009 [−0.019, −0.001]) | +3.1 / +3.4 / −1.4 |
| KL | trees | n.s. on all three | as above |
| gold ΔNLL | ridge | n.s. on all three | +8.0 / +3.7 / +3.8 |
| gold ΔNLL | trees | n.s. on ConvFinQA and QuAC, **worse** on CoQA (−0.051 [−0.083, −0.019]) | as above |

- **It captures nothing.** On its own target it beats the fixed selector in 1 of 18 runs and loses in 2, which is what chance gives. Its share of the oracle's gain is between −34% and +26%.
- **The oracle's headroom is mostly noise in the outcome.** Choosing by score afterwards gains 7–15 points, but with greedy decoding near-identical caches flip a binary or F1 answer either way, and nothing available before the answer predicts which way. Choosing by KL, the oracle's score gain is only −1 to +3 points.
- **So the paper uses one fixed selector per budget,** and the choice between recency and `split25` / `split50` is a choice between accuracy and KL that dev cannot settle at this size. Test, or more conversations, decides.

**Caveats.** Dev only; 30–60 conversations per benchmark; one seed. P was not tuned: {0, 25, 50} were fixed before the run, and calling `split25` / `split50` best by KL picks among three on dev itself. The router was not run on the 20% section's records (RaReCache, BM25), which are on Audrey's laptop. Reports: `archive/preliminary/results/split20_2026-12-02.{csv,json}` (from the pod at 9e9ef3a, clean), `archive/preliminary/results/selector_router_split20_{drop,kl,dnll}_{ridge,gbt}.{txt,json}`. The records and logs are on Ben's laptop (`kvroute/data/split20_runpod_2026-12-02/`).

## Every deployable selector on the test split, at 5% and 20% (2026-12-03)

The first selector numbers on **test** (`RUNBOOK.md`). Each study ran once, with dev's settings
unchanged, and no selector was changed after its records were read. It ran **before** all of dev
(next section) picked a winner, so it has neither "small and precise" nor the cross-encoder, and has
`split25` only at 20%.
- **Conditions:** cold, translated, recency (`tail`), the trees (`predicted`), RaReCache (`rare`) and
  the 3B's attention (`attn`) at both budgets; the annotated evidence (the ceiling) at 5%, `split25`
  at 20%.
- 60 ConvFinQA, 30 CoQA and 30 QuAC **test** conversations (161 / 424 / 189 turns), 3B → 8B, src
  rollout, rebuilt in one pass, each selector's own compute inside TTFT (`timing.include_selector`),
  median of 5 after 2 warmup. One A40 (Runpod), commit `9942b86`, clean tree. Cold and translated ran
  in both studies and score identically turn for turn.
- Loss = cold accuracy − condition accuracy, in points [95% CI, resampling conversations]. Cold
  accuracy: 56.5 / 69.8 / 37.0; cold TTFT 206 / 123 / 183 ms (ConvFinQA / CoQA / QuAC).

**At 5% of the history** (`test05`):

| condition | rebuilt (%) CFQ / CoQA / QuAC | ConvFinQA loss | CoQA loss | QuAC loss | KL (CFQ / CoQA / QuAC) | TTFT / cold |
|---|---|---|---|---|---|---|
| translated | 0 | 11.2 [5.7, 16.5] | 1.2 [−1.2, 3.6] | 7.6 [3.3, 12.3] | 0.46 / 0.18 / 0.12 | 0.61 / 0.72 / 0.61 |
| recency (`tail`) | 4.5 / 4.5 / 4.6 | 6.2 [0.6, 11.7] | 0.7 [−1.4, 2.8] | 6.0 [1.8, 11.1] | 0.18 / 0.13 / 0.09 | 0.65 / 0.78 / 0.66 |
| trees (`predicted`) | 4.5 / 4.5 / 4.6 | 1.9 [−4.4, 8.0] | 0.2 [−2.0, 2.6] | 5.2 [1.3, 9.4] | 0.37 / 0.17 / 0.12 | 0.68 / 0.82 / 0.68 |
| 3B attention (`attn`) | 4.5 / 4.5 / 4.6 | 1.9 [−4.5, 7.7] | −1.2 [−3.2, 1.0] | 2.9 [−0.6, 6.3] | 0.37 / 0.17 / 0.09 | 0.89 / 1.14 / 0.88 |
| RaReCache (`rare`) | 4.5 / 4.5 / 4.6 | 11.8 [6.4, 17.5] | −1.0 [−3.3, 1.4] | 6.3 [1.4, 10.9] | 0.31 / 0.16 / 0.11 | 1.05 / 1.19 / 1.05 |
| annotated evidence (ceiling) | 5.4 / 2.0 / 2.3 | −1.2 [−7.6, 4.8] | −2.1 [−4.8, 0.5] | −3.2 [−6.0, −0.5] | 0.41 / 0.18 / 0.10 | 0.65 / 0.76 / 0.65 |

**At 20% of the history** (`test20`):

| condition | rebuilt (%) CFQ / CoQA / QuAC | ConvFinQA loss | CoQA loss | QuAC loss | KL (CFQ / CoQA / QuAC) | TTFT / cold |
|---|---|---|---|---|---|---|
| translated | 0 | 11.2 [5.7, 16.5] | 1.2 [−1.2, 3.6] | 7.6 [3.3, 12.3] | 0.46 / 0.18 / 0.12 | 0.60 / 0.71 / 0.61 |
| recency (`tail`) | 18 | 3.7 [−2.0, 10.1] | 2.1 [−0.5, 4.9] | 2.9 [0.3, 5.9] | 0.12 / 0.10 / 0.05 | 0.74 / 0.80 / 0.74 |
| trees (`predicted`) | 18 | 1.9 [−3.5, 6.7] | −2.3 [−4.6, −0.2] | −0.2 [−4.5, 4.1] | 0.35 / 0.15 / 0.09 | 0.77 / 0.84 / 0.77 |
| `split25` | 18 | 0.6 [−3.8, 5.2] | 1.4 [−1.2, 4.2] | 0.8 [−2.1, 4.2] | 0.11 / 0.09 / 0.06 | 0.77 / 0.84 / 0.77 |
| 3B attention (`attn`) | 18 | 4.3 [−0.7, 9.3] | −2.2 [−4.3, −0.2] | 1.4 [−2.1, 5.0] | 0.34 / 0.11 / 0.08 | 0.96 / 1.13 / 0.98 |
| RaReCache (`rare`) | 18 | 5.6 [0.7, 10.4] | 0.4 [−1.6, 2.6] | 6.4 [2.2, 10.4] | 0.14 / 0.13 / 0.09 | 1.14 / 1.21 / 1.15 |

Median selection time per turn, inside the TTFT above: the trees and `split25` 4–7 ms, the 3B's
attention 41–46 ms, RaReCache 48–77 ms (overstated, see the caveats).

Paired by turn, score gain of b over a [95% CI]; rows marked × compare across the two studies (the
same test turns):

| b vs a | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| 20%: trees vs recency | +1.9 [−3.3, 7.4] | **+4.4** [1.5, 7.5] | +3.2 [−0.3, 7.3] |
| 20%: attention vs recency | −0.6 [−5.8, 5.0] | **+4.3** [1.7, 7.2] | +1.5 [−1.3, 4.8] |
| 20%: `split25` vs recency | +3.1 [−1.9, 8.1] | +0.7 [−0.8, 2.3] | +2.1 [−0.0, 4.6] |
| 20%: RaReCache vs recency | −1.9 [−7.0, 3.1] | +1.7 [−0.9, 4.5] | −3.4 [−6.8, 0.2] |
| 20%: trees vs RaReCache | +3.7 [−1.2, 8.7] | **+2.7** [0.9, 4.6] | **+6.6** [3.2, 10.5] |
| 20%: attention vs RaReCache | +1.2 [−3.7, 6.4] | **+2.6** [0.9, 4.3] | **+5.0** [1.0, 9.1] |
| 20%: `split25` vs RaReCache | **+5.0** [1.3, 8.9] | −1.0 [−3.6, 1.4] | **+5.5** [1.8, 9.3] |
| 20%: `split25` vs trees | +1.2 [−3.8, 6.4] | **−3.7** [−6.9, −1.0] | −1.1 [−4.3, 1.7] |
| 5%: trees vs RaReCache | **+9.9** [2.1, 18.0] | −1.2 [−3.0, 0.5] | +1.0 [−2.1, 4.3] |
| 5%: attention vs RaReCache | **+9.9** [3.0, 17.3] | +0.1 [−1.9, 1.9] | +3.3 [−0.0, 6.8] |
| 5%: evidence vs trees | +3.1 [−1.4, 8.1] | **+2.3** [0.4, 4.2] | **+10.8** [7.2, 14.6] |
| × trees at 20% vs trees at 5% | +0.0 [−4.6, 4.8] | **+2.5** [0.2, 5.2] | **+5.5** [2.7, 8.6] |
| × trees at 5% vs RaReCache at 20% | +3.7 [−2.5, 9.7] | +0.2 [−2.0, 2.2] | +1.1 [−2.1, 4.3] |
| × attention at 5% vs RaReCache at 20% | +3.7 [−2.0, 9.8] | +1.5 [−0.4, 3.1] | **+3.4** [0.5, 6.5] |

- **RaReCache is the weakest selector on test.** At 20% the trees, the attention or `split25` beat
  it significantly on at least two benchmarks each; at 5% on ConvFinQA it loses 11.8 points, no
  better than translating (11.2), and the trees and the attention beat it by 9.9.
- **Against recency, the test sample is too small to settle most comparisons.** At 20% the trees and
  the attention gain about 4 points on CoQA; nothing else differs significantly from recency.
  `split25` points the same way as on all of dev (+3.1 / +0.7 / +2.1) without reaching significance
  here.
- **A small budget is enough to match RaReCache at 20%:** the trees at 5% are not significantly
  different from it on accuracy, and the attention at 5% beats it on QuAC (+3.4).
- **Going from 5% to 20% helps the trees on CoQA and QuAC** (+2.5, +5.5), not on ConvFinQA (+0.0).
- **Recency stays closest to cold's predictions:** the trees and the attention have higher KL than
  recency almost everywhere, while `split25` matches recency's KL (0.11 / 0.09 / 0.06 against 0.12 /
  0.10 / 0.05).
- **The annotated evidence is still the ceiling:** at 2–5% of the history it beats cold on QuAC
  (−3.2 [−6.0, −0.5]) and the trees by 10.8 points there.
- **Time:** the trees and `split25` cost 0.77–0.84× cold's TTFT at 20% and 0.68–0.82× at 5%. The
  attention selector's 41–46 ms of 3B prefill puts it at 0.88–1.14× cold, above cold on CoQA.

**Caveats.** 30–60 conversations per benchmark and one seed, greedy decoding, so most intervals are
wide; all of dev (next section) is where the selectors separate. Dev chose these settings, but this
run came before dev picked a winner, so it does not test the selectors the paper now favours.
**RaReCache's selection time here is overstated:** the scorer re-ran the map, charging about one
more translation to selection (fixed 2026-12-03, after this run; see "Selectors at 20%…"), so its
TTFT of 1.05–1.21× cold is an upper bound. The rankers were trained with the gold previous answer;
here they read the 3B's own. The evidence is skipped on turns without an annotation (419 of 424 CoQA
and 157 of 189 QuAC turns), and QuAC's evidence is its answer span. TTFT from one GPU type (A40).
Reports: `results/test05_2026-12-03.{csv,json}`, `results/test20_2026-12-03.{csv,json}`; the
cross-study rows come from the same records. The records are on Audrey's laptop
(`kvroute/data/test_runpod_2026-12-03/recompute/`).

## Every selector on all of dev (2026-12-04)

The sections above compare selectors on 30–60 dev conversations per benchmark, where no paired difference against recency was significant. This run puts every selector on **all of dev**: 691 ConvFinQA, 1,421 CoQA and 2,314 QuAC conversations (1,841 / 20,285 / 14,356 labelled turns; 361,859 records), 3B → 8B, src rollout, at one budget, 20% of the history. Design: `docs/superpowers/specs/2026-12-03-fulldev-selectors-design.md` (branch `fulldev-selectors`).
- **Conditions (10):** cold, translated, the annotated evidence (ceiling), recency (`tail`), the trees (`predicted`), `split25` (Ben), the 3B's attention (`attn`), and two new ones:
  - **`recompute_xenc`**: Wency's predictor #3 (a cross-encoder fine-tuned on train part A, inside trees fitted on part B, with bge-small cosines) run live each turn. Its features are built by `evidence_neural` both offline and live (`tests/test_xenc_ranker.py` checks they agree row for row); live, the query reads the 3B's own previous answer. On 40 dev conversations its top unit is the evidence 0.88 / 0.73 / 0.41 of the time, against Wency's offline 0.88 / 0.76 / 0.40.
  - **"small and precise", `recompute_precise{xenc,trees}`**: the template's special tokens, the last 64 history tokens and the ranker's top 2 units, with no percentage budget.
- Every selector's own compute is inside TTFT (`timing.include_selector`); timings are the median of 5 after 2 warmup, rebuilt in one pass.
- Run: 8 A40s (Runpod CA-MTL-1, one shared network volume), `--shard i/8`, commit `9b6ba45`, clean tree. The models were fitted once on a laptop (versions matching the pods) and shipped in a checksummed archive (`kvroute/manifest.py`). About 16.5 h. Every shard ended with all steps ok; the only skips are the evidence ceiling on turns with no annotation.
- Loss = cold accuracy − condition accuracy, in points [95% CI, resampling conversations].

| condition | rebuilt (%) CFQ / CoQA / QuAC | ConvFinQA loss | CoQA loss | QuAC loss | KL (CFQ / CoQA / QuAC) | TTFT / cold |
|---|---|---|---|---|---|---|
| translated | 0 | 8.4 [6.3, 10.5] | 4.0 [3.6, 4.5] | 3.9 [3.3, 4.4] | 0.43 / 0.22 / 0.15 | 0.59 / 0.71 / 0.61 |
| recency (`tail`) | 18 | 2.4 [1.0, 3.9] | 2.0 [1.6, 2.3] | 2.3 [1.8, 2.8] | 0.16 / 0.12 / 0.07 | 0.74 / 0.80 / 0.74 |
| trees (`predicted`) | 18 | 1.8 [−0.1, 3.8] | 1.3 [0.9, 1.7] | 1.1 [0.6, 1.6] | 0.37 / 0.16 / 0.11 | 0.77 / 0.84 / 0.77 |
| **`split25`** | 18 | **−0.3** [−1.5, 0.9] | 1.4 [1.0, 1.7] | 0.8 [0.4, 1.3] | **0.10** / 0.12 / 0.07 | 0.77 / 0.84 / 0.77 |
| 3B attention | 18 | 2.3 [0.5, 4.2] | 0.5 [0.1, 0.8] | 0.1 [−0.3, 0.5] | 0.36 / 0.13 / 0.09 | 0.97 / 1.15 / 1.00 |
| cross-encoder (`xenc`) | 18 | 2.6 [0.7, 4.6] | 0.6 [0.2, 0.9] | 0.7 [0.3, 1.1] | 0.37 / 0.14 / 0.10 | 0.88 / 0.95 / 0.89 |
| **small and precise, trees** | 13 / 27 / 18 | 0.9 [−0.4, 2.2] | 0.8 [0.5, 1.1] | 0.9 [0.5, 1.4] | 0.13 / 0.09 / 0.07 | **0.70** / 0.92 / 0.77 |
| **small and precise, xenc** | 13 / 27 / 18 | 0.3 [−1.1, 1.6] | **0.4** [0.1, 0.7] | 0.7 [0.3, 1.0] | 0.13 / **0.07** / **0.07** | 0.81 / 1.02 / 0.88 |
| annotated evidence (ceiling) | 5 / 2 / 2 | −0.3 [−2.2, 1.6] | −1.1 [−1.5, −0.7] | −1.8 [−2.4, −1.3] | 0.40 / 0.18 / 0.13 | 0.63 / 0.74 / 0.64 |

Cold accuracy: 50.8 / 69.6 / 33.6. Paired by turn, score gain of b over a [95% CI]:

| b vs a | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| `split25` vs recency | **+2.7** [1.2, 4.2] | **+0.6** [0.3, 0.9] | **+1.5** [1.0, 1.9] |
| precise (trees) vs recency | **+1.5** [0.1, 3.0] | **+1.2** [0.8, 1.5] | **+1.4** [1.0, 1.8] |
| precise (xenc) vs recency | **+2.2** [0.7, 3.6] | **+1.5** [1.2, 1.9] | **+1.7** [1.2, 2.1] |
| xenc vs recency | −0.2 [−2.1, 1.7] | **+1.4** [1.0, 1.8] | **+1.6** [1.1, 2.1] |
| attention vs recency | +0.1 [−1.9, 2.0] | **+1.5** [1.0, 1.9] | **+2.2** [1.7, 2.7] |
| trees vs recency | +0.6 [−1.5, 2.5] | **+0.7** [0.2, 1.1] | **+1.2** [0.8, 1.7] |
| precise (trees) vs `split25` | **−1.2** [−2.2, −0.1] | **+0.6** [0.3, 0.9] | −0.1 [−0.4, 0.2] |
| precise (xenc) vs `split25` | −0.5 [−1.6, 0.6] | **+1.0** [0.7, 1.3] | +0.2 [−0.2, 0.6] |
| precise (xenc) vs precise (trees) | +0.7 [−0.2, 1.4] | **+0.4** [0.1, 0.6] | +0.3 [−0.1, 0.6] |
| precise (xenc) vs xenc at 20% | **+2.3** [0.4, 4.3] | +0.2 [−0.2, 0.5] | +0.0 [−0.3, 0.4] |
| evidence vs xenc | **+2.9** [1.7, 4.2] | **+1.7** [1.4, 2.0] | **+4.0** [3.6, 4.5] |

- **On all of dev, recency is beaten.** Every selector that reads the document (the trees, `split25`, the cross-encoder, the attention, both "small and precise") gains significantly over recency on CoQA and QuAC, by 0.6–2.2 points. The 30–60-conversation runs could not see gains of this size.
- **On ConvFinQA only the selectors that keep the template's special tokens and the recent tail beat recency:** `split25` (+2.7), small and precise with either ranker (+1.5, +2.2). The rankers alone at 20% (trees, cross-encoder, attention) tie it and have twice its KL. Those tokens are what the translator gets wrong worst (2026-11-30), and recency covers them only by accident.
- **`split25` is the best value:** at cold on ConvFinQA, within 1.4 / 0.8 points of cold on CoQA / QuAC, the lowest KL on ConvFinQA, no neural model, and 0.77–0.84 of cold's TTFT.
- **Small and precise is the most accurate on CoQA** (0.4 points from cold, lowest KL) **but is not small there:** the last 64 tokens plus the template tokens plus 2 units come to 27% of a CoQA history, more than the 20% budget, so it is not an equal-budget comparison on CoQA. On ConvFinQA it rebuilds 13% and on QuAC 18%. With the trees it reaches 0.70 of cold's TTFT on ConvFinQA, the cheapest selector there.
- **The neural rankers are not worth their time as live selectors.** The cross-encoder costs 0.88–0.95 of cold's TTFT and the 3B attention 0.97–1.15 (above cold on CoQA), for gains the trees-based selectors match. Inside "small and precise", the cross-encoder over the trees is worth 0.3–0.7 points, significant only on CoQA.
- **The annotated evidence is still the ceiling,** 1.7–4.0 points above the cross-encoder at a tenth of the budget: choosing precisely still has room.

**Caveats.** Dev only, so selectors were chosen on the data they are reported on; test decides. One seed, greedy decoding. The rankers were trained with the **gold** previous answer; live they read the 3B's own. "Small and precise" rebuilds more than 20% on CoQA. QuAC's evidence is its answer span (an upper bound for any annotation-trained ranker). TTFT from one GPU type (A40), short histories (cold 117–196 ms). Report: `results/fulldev_2026-12-04.{csv,json}`. The records and logs are on Katherine's laptop (`~/fulldev_results/shard<k>/`) and on the Runpod network volume.

## The dev winners on all of test (2026-12-06)

The test run of record (`RUNBOOK.md`). It puts the selectors all of dev chose on **every
test conversation**: 690 ConvFinQA, 1,411 CoQA and 2,313 QuAC (1,827 / 20,208 / 14,388 labelled
turns; 324,839 records). 3B → 8B, src rollout, 20% of the history, with the same settings and the
same fitted models as all of dev (Katherine's checksummed archive). It ran once, and nothing was
changed after reading it.
- **Conditions (9):** cold and translated; recency (`tail`); the dev winners `split25` and "small
  and precise" with either ranker (`precisetrees`, `precisexenc`); the trees alone (`predicted`);
  RaReCache (`rare`); and the annotated evidence (the ceiling).
- **Left out from dev:** the 3B's attention and the cross-encoder at 20%. Both are too slow live,
  and small and precise with the cross-encoder beat the cross-encoder at 20%.
- **RaReCache is calibrated as the paper calibrates it.** Its basis is now fitted per benchmark,
  from that benchmark's train conversations (`rare.calib: task`), not from UltraChat, and it carries
  the 2026-12-03 timing fix. The fidelity check improved, but it is still short of the paper's
  numbers, so it stays "RaReCache as we read the paper":

  | | ConvFinQA | CoQA | QuAC | paper |
  |---|---|---|---|---|
  | overlap, layer 8 vs layer 24 | 0.57 | 0.49 | 0.49 | 0.87 |
  | each layer vs the shared set | 0.72 | 0.64 | 0.66 | 0.86–0.97 |
  | earlier runs (one UltraChat basis for all three), layer 8 vs layer 24 | 0.46 | 0.46 | 0.46 | 0.87 |
- **Timing:** rebuilt in one pass, with each selector's own compute inside TTFT
  (`timing.include_selector`); median of 5 after 2 warmup.
- **Run:** 8 A40s (Runpod CA-MTL-1, one shared network volume), `--shard i/8`, commit `fceedb9`,
  clean tree, about 16 h. Every shard ended with all steps ok. The only skips are the evidence
  ceiling on its 2,968 turns with no annotation.
- **Loss** = cold accuracy − condition accuracy, in points [95% CI, resampling conversations].

| condition | rebuilt (%) CFQ / CoQA / QuAC | ConvFinQA loss | CoQA loss | QuAC loss | KL (CFQ / CoQA / QuAC) | TTFT / cold |
|---|---|---|---|---|---|---|
| translated | 0 | 7.4 [5.5, 9.4] | 3.7 [3.3, 4.1] | 4.2 [3.7, 4.8] | 0.42 / 0.22 / 0.15 | 0.60 / 0.72 / 0.62 |
| recency (`tail`) | 18 | 2.7 [1.2, 4.3] | 1.7 [1.3, 2.1] | 2.6 [2.1, 3.0] | 0.16 / 0.12 / 0.07 | 0.74 / 0.81 / 0.75 |
| trees (`predicted`) | 18 | 1.0 [−0.8, 2.9] | 1.2 [0.9, 1.6] | 1.1 [0.7, 1.6] | 0.35 / 0.16 / 0.11 | 0.77 / 0.85 / 0.78 |
| RaReCache (`rare`) | 18 | 6.8 [5.0, 8.7] | 2.8 [2.4, 3.2] | 2.9 [2.4, 3.4] | 0.37 / 0.18 / 0.12 | 0.78 / 0.86 / 0.79 |
| **`split25`** | 18 | **−0.6** [−2.0, 0.8] | 1.4 [1.1, 1.7] | 0.9 [0.5, 1.3] | **0.09** / 0.11 / 0.08 | 0.77 / 0.85 / 0.77 |
| **small and precise, trees** | 13 / 27 / 18 | 1.2 [−0.1, 2.6] | 0.6 [0.3, 0.9] | 1.4 [0.9, 1.8] | 0.12 / 0.09 / 0.08 | **0.71** / 0.93 / 0.77 |
| **small and precise, xenc** | 13 / 27 / 17 | 0.9 [−0.5, 2.3] | **0.2** [−0.1, 0.5] | **0.5** [0.1, 0.9] | 0.12 / **0.07** / **0.07** | 0.82 / 1.04 / 0.88 |
| annotated evidence (ceiling) | 5 / 2 / 2 | −0.5 [−2.4, 1.4] | −1.0 [−1.4, −0.7] | −2.3 [−2.8, −1.8] | 0.37 / 0.18 / 0.13 | 0.64 / 0.75 / 0.65 |

Cold accuracy: 51.5 / 69.7 / 33.6; cold TTFT 198 / 122 / 178 ms (ConvFinQA / CoQA / QuAC). Median
selection time per turn, inside the TTFT above: the trees, `split25` and small and precise with the
trees 4.5–6.1 ms; RaReCache 6.5–8.2 ms; small and precise with the cross-encoder 18–27 ms.

Paired by turn, score gain of b over a [95% CI]. The rows marked + are not among the runbook's
comparisons. They come from the same records, with more `--compare` flags (see Reproduce).

| b vs a | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| `split25` vs recency | **+3.3** [1.8, 5.0] | +0.3 [0.0, 0.6] | **+1.7** [1.2, 2.1] |
| precise (trees) vs recency | +1.5 [−0.1, 3.1] | **+1.1** [0.8, 1.4] | **+1.2** [0.8, 1.6] |
| precise (xenc) vs recency | **+1.9** [0.3, 3.4] | **+1.5** [1.2, 1.8] | **+2.1** [1.6, 2.5] |
| trees vs recency | +1.7 [−0.4, 3.8] | **+0.5** [0.1, 0.9] | **+1.5** [1.0, 1.9] |
| RaReCache vs recency | **−4.1** [−5.8, −2.4] | **−1.1** [−1.5, −0.7] | −0.3 [−0.8, 0.1] |
| `split25` vs RaReCache | **+7.4** [5.6, 9.3] | **+1.4** [1.0, 1.8] | **+2.0** [1.5, 2.4] |
| precise (trees) vs RaReCache | **+5.6** [3.8, 7.5] | **+2.1** [1.8, 2.5] | **+1.6** [1.1, 2.1] |
| precise (xenc) vs RaReCache | **+6.0** [4.1, 7.9] | **+2.6** [2.2, 3.0] | **+2.4** [1.9, 2.9] |
| trees vs RaReCache | **+5.8** [3.8, 7.8] | **+1.6** [1.2, 1.9] | **+1.8** [1.3, 2.2] |
| + precise (xenc) vs `split25` | **−1.5** [−2.7, −0.3] | **+1.2** [0.9, 1.5] | **+0.4** [0.0, 0.7] |
| + precise (trees) vs `split25` | **−1.8** [−3.0, −0.7] | **+0.8** [0.5, 1.0] | **−0.4** [−0.7, −0.2] |
| + precise (xenc) vs precise (trees) | +0.3 [−0.4, 1.1] | **+0.4** [0.2, 0.7] | **+0.8** [0.5, 1.1] |
| evidence vs precise (xenc) | +1.4 [−0.6, 3.2] | **+1.2** [0.9, 1.6] | **+2.9** [2.4, 3.4] |

- **Test confirms dev: recency is beaten.** Small and precise with the cross-encoder beats recency
  on all three benchmarks (+1.9 / +1.5 / +2.1, against dev's +2.2 / +1.5 / +1.7). `split25` beats it
  on ConvFinQA and QuAC (+3.3, +1.7, against dev's +2.7, +1.5); on CoQA its gain (+0.3 [0.0, 0.6])
  sits at the edge of significance, where dev's +0.6 was significant. Small and precise with the
  trees beats recency on CoQA and QuAC, and its ConvFinQA gain (+1.5 [−0.1, 3.1]) misses
  significance, where dev's +1.5 was just significant. Every gain on test is within about one point
  of its dev value.
- **RaReCache, calibrated as the paper, is still the weakest selector,** and on test it is worse
  than recency: −4.1 points on ConvFinQA and −1.1 on CoQA, tied on QuAC. Every one of our selectors
  beats it on all three benchmarks, by 1.4–7.4 points. Its loss on ConvFinQA (6.8) is nearly
  translating's (7.4). Its timing is no longer the issue: with the 2026-12-03 fix it costs 0.78–0.86×
  cold, within 0.02 of `split25`.
- **Which winner depends on the benchmark.** On ConvFinQA `split25` is best: at cold, and better
  than either small and precise (+1.5, +1.8). On CoQA small and precise with the cross-encoder is
  within 0.2 points of cold, but it rebuilds 27% there against `split25`'s 18%, so that comparison
  is not at an equal budget. On QuAC small and precise with the cross-encoder is best, 0.5 from
  cold, at the same 17–18% as `split25`.
- **The cross-encoder earns a little inside small and precise:** +0.3 / +0.4 / +0.8 over the trees,
  significant on CoQA and QuAC, for about 15–20 ms more selection per turn. That puts it at 1.04×
  cold on CoQA, above cold; with the trees it stays at 0.71–0.93×.
- **`split25` remains the best value:** no neural model, 0.77–0.85× cold's TTFT, the lowest KL on
  ConvFinQA, and within 1.4 / 0.9 points of cold on CoQA / QuAC.
- **The annotated evidence is still the ceiling:** at 2–5% of the history it beats cold on CoQA and
  QuAC, and it beats the best selector by 1.2 / 2.9 points on those two.

**Caveats.** One seed, greedy decoding. Dev chose these selectors and settings, and test was read
once. The rankers were trained with the **gold** previous answer; live they read the 3B's own.
Small and precise rebuilds 27% of a CoQA history, more than the 20% budget. QuAC's evidence is its
answer span, and the evidence is skipped on turns without an annotation (258 of 20,208 CoQA and
2,710 of 14,388 QuAC turns). RaReCache's fidelity is still below the paper's (table above).
TTFT from one GPU type (A40), short histories (cold 122–198 ms). The capability gap between 3B and
8B is not measured on these benchmarks, so "loss" is against the 8B's own cold answer.
Report: `results/fulltest_2026-12-06.{csv,json}` (regenerated at `0539766` to fix its provenance;
the tables are identical). RaReCache's fit log: `/workspace/deploy/rare_fulltest.log`, not kept
when the volume was deleted; its fidelity numbers are in the table above. The records and logs are
on Audrey's laptop (`~/fulltest_results/shard<k>/`).

## Reproduce

The experiments run on the GPU pod; the plotting commands can run on a laptop. `archive/preliminary/setup_pod.sh` installs the pod dependencies for Exp 1–3 (it needs `HF_TOKEN`); every later run uses `setup_cluster.sh`.

| Step | Command |
|---|---|
| Exp 1 | `bash archive/preliminary/experiments/exp1_ttft/run_exp1.sh both`, then `python archive/preliminary/experiments/exp1_ttft/analyze_exp1.py` |
| Exp 2 | `python archive/preliminary/experiments/exp2_traces/simulate.py` |
| Exp 3 | `cd archive/preliminary/experiments/exp3_kv_translate && python smoke_checks.py && bash run_full.sh && python analyze_exp3.py` |
| Plots beside the tables (`archive/preliminary/plots/table_*.png`) | `python archive/preliminary/plots/results_tables.py` (laptop; reads `archive/preliminary/results/*.csv`; needs pandas, matplotlib) |
| Benchmark shape | `python plots/bench_turn_stats.py COQA_TRAIN.parquet QUAC_TRAIN.parquet` (laptop; needs pandas, pyarrow, matplotlib) |
| Router choices plot | `python archive/router/plots/router_choices.py archive/router/results/route_sim_ckpt20.csv archive/router/plots/router_choices_ckpt20.png` (laptop; needs pandas, matplotlib) |
| Frontier plot (`archive/router/plots/f4_frontier_ckpt20.png`) | `python -m kvroute.route.simulate --config route_sim`, then `python -m kvroute.figures.f4_frontier kvroute/data/route/route_sim.csv --mu 0.01` (laptop; needs the label records and the predictor's output under `kvroute/data/`; set `OMP_NUM_THREADS=1` or the simulator takes over an hour) |
| Paper-style checkpoint curves | `python archive/router/plots/paper_router_ckpt20.py` (laptop; reads `archive/router/results/route_sim_ckpt20.csv`; needs matplotlib; writes PNG, SVG, PDF and source JSON) |
| Predictor decisions plot | `python archive/router/plots/predictor_decisions.py PREDICT_DIR RECORDS_DIR archive/router/plots/predictor_decisions.png` (laptop, from the repo root; the predictor's output folder and the label records; needs pandas, matplotlib) |
| Safety predictor plot | `python archive/router/plots/predictor_ckpt20.py archive/router/results/predictor_ckpt20_summary.csv archive/router/plots/predictor_ckpt20.png` (laptop; needs pandas, matplotlib) |
| Heo et al. comparison | `python archive/preliminary/plots/heo_compare.py RECORDS_DIR archive/preliminary/plots/heo_compare.png` (laptop, from the repo root; `RECORDS_DIR` holds `labels_primary_convqa.src.jsonl` and `labels_primary_down.src.jsonl`; needs matplotlib) |
| Figures for slides | `python archive/preliminary/plots/slide_findings.py` (laptop; reads result CSVs and the A40 summary in this file; needs numpy and matplotlib; writes PNG, SVG, PDF, preview, source manifest and ZIP) |
| ConvFinQA own-history gap | Ran from branch `convfinqa-pilot` (`bash runpod_pilot.sh` there). On `main`: `python -m kvroute.labels.run --config labels_primary_down_convfinqa --rollout src --split train --limit 60 --conditions cold,nohist`, then `python -m kvroute.labels.gap 'kvroute/data/records/labels_primary_down_convfinqa.src*.jsonl' --out kvroute/data/gap/convfinqa_down` (the report runs on a laptop) |
| ConvFinQA gold-history gap, rescored | `python -m kvroute.labels.gap_probe --config gap_probe_convfinqa --rescore` (laptop; needs the probe's `gap_dev_*.jsonl` and the staged ConvFinQA data; writes `rescored/` beside them) |
| KV rebuild study | On a 48 GB pod: `bash runpod_rebuild.sh` (steps in CLAUDE.md). Then, on a laptop, with `R=kvroute/data/rebuild_runpod_2026-11-30/recompute`: `python -m kvroute.labels.rebuild "$R/labels_recompute_*.src.jsonl" --out results/rebuild_2026-11-30 --compare translated:hybrid_64 --compare translated:hybrid_128 --compare translated:recompute_special --compare recompute_system:hybrid_16 --compare recompute_questions:recompute_answers --compare recompute_system:recompute_dialogue --compare translated:recompute_pretext`, and `python -m kvroute.figures.f5_rebuild "$R/labels_recompute_*.src.jsonl" --out plots/f5_rebuild` (needs matplotlib) |
| Evidence study | On a 48 GB pod: `STUDY=evidence bash runpod_rebuild.sh` (branch `evidence-recompute`; steps in CLAUDE.md). Then, on a laptop, with `R=kvroute/data/evidence_runpod_2026-12-01/recompute`: `python -m kvroute.labels.rebuild "$R/labels_evidence_*.src.jsonl" --out archive/preliminary/results/evidence_2026-12-01 --compare recompute_decoy:recompute_evidence --compare recompute_recent:recompute_evidence --compare recompute_dialogue:recompute_evidence_dialogue --compare recompute_decoy_dialogue:recompute_evidence_dialogue` |
| Pointer check (evidence study) | On a laptop, no GPU: `python -m kvroute.labels.pointer "$R/labels_evidence_*.src.jsonl" --tokenizer meta-llama/Llama-3.1-8B-Instruct --out archive/preliminary/results/pointer_2026-12-01`, with `R` as for the evidence study. The run of record used the cached `NousResearch/Meta-Llama-3.1-8B-Instruct` tokenizer, whose template the script patches; it verifies every turn's spans against the pod's token counts |
| Evidence retrieval, offline | On a laptop: `python -m kvroute.predict.evidence --split dev --mult 1 --out archive/preliminary/results/evidence_retrieval_dev_x1` (and `--mult 4`) |
| BM25 vs recency on the GPU | On a 48 GB pod: `STUDY=retrieved bash runpod_rebuild.sh` (branch `evidence-recompute`). Then, on a laptop, with `R=kvroute/data/retrieved_runpod_2026-12-01/results/recompute`: `python -m kvroute.labels.rebuild "$R/labels_retrieved_*.src.jsonl" --out archive/preliminary/results/retrieved_2026-12-01 --compare hybrid_64:recompute_retrieved --compare recompute_retrieved:recompute_evidence`, and `python -m kvroute.labels.headroom "$R/labels_retrieved_*.src.jsonl" --candidates hybrid_64,recompute_retrieved --select-by kl` (and `--select-by dnll`) |
| Selectors at 20% (recency, BM25, ranker, RaReCache) | On a 48 GB pod: `STUDY=rare20 bash runpod_rebuild.sh` (branch `evidence-recompute`; fits the RaReCache basis and the ranker first). The report is in its log and `rare20.{csv,json}`. Headroom, on a laptop, with `R=kvroute/data/rare20_runpod_2026-12-01/results/recompute`: `python -m kvroute.labels.headroom $R/labels_rare20_convfinqa.src.jsonl $R/labels_rare20_convqa.src.jsonl --candidates recompute_tail,recompute_rare,recompute_predicted,recompute_retrieved --select-by kl` (and `--select-by dnll`) |
| One-pass timing at 20% | On a 48 GB pod: `STUDY=rare20_onepass bash runpod_rebuild.sh` (~1 h on an A40 at its defaults: 20 ConvFinQA, 10 CoQA, 10 QuAC) |
| Split budget at 20% (#8) | On a 48 GB pod: `STUDY=split20 bash runpod_rebuild.sh` (branch `split-router`; ~2.7 h on an A40; fits the ranker first). The report, with its paired comparisons, is in its log and `split20.{csv,json}` |
| Per-turn selector router (#9) | On a laptop, with `R=kvroute/data/split20_runpod_2026-12-02/recompute`: `python -m kvroute.predict.selector_router $R/labels_split20_convfinqa.src.jsonl $R/labels_split20_convqa.src.jsonl --candidates recompute_tail,recompute_predicted,recompute_split0,recompute_split25,recompute_split50 --target drop --model ridge --out archive/preliminary/results/selector_router_split20_drop_ridge` (and `--target kl` / `dnll`, `--model gbt`); needs scikit-learn and the staged benchmark data |
| Evidence ranker, offline | On a laptop: `python -m kvroute.predict.evidence_model fit`, then `python -m kvroute.predict.evidence_model eval --split dev --out archive/preliminary/results/evidence_model_dev` (and `--no-answer --out archive/preliminary/results/evidence_model_dev_noanswer`); needs scikit-learn |
| Evidence rankers #4 and #5, offline | On a GPU pod (a 48 GB A40 took 21 min), branch `evidence-3b-probe`: `python -m kvroute.predict.evidence_3b extract --split train && python -m kvroute.predict.evidence_3b extract --split dev` (writes `kvroute/data/evidence_3b/`; resumes). Then on a laptop, CPU only (~15 min): `python -m kvroute.predict.evidence_3b_eval --out archive/preliminary/results/evidence_3b_dev`; needs scikit-learn |
| 3B attention as a selector, at 5% and 20% | On a 48 GB pod, branch `evidence-3b-probe`: `archive/preliminary/RUNBOOK_phase1_attn.md` (`STUDY=attn05 bash runpod_rebuild.sh; STUDY=attn20 bash runpod_rebuild.sh`; ~4 h on an A40, the 3B feature extraction and ranker fit included). Then, on a laptop, with `R` the folder of the records: `python -m kvroute.labels.rebuild "$R/labels_attn05_*.src.jsonl" --out archive/preliminary/results/attn05_2026-12-02 --compare recompute_tail:recompute_attn --compare recompute_predicted:recompute_attn --compare translated:recompute_attn --compare recompute_attn:recompute_evidence` (and `attn20`, without the last `--compare`) |
| Evidence rankers #2 and #3, offline | On a laptop or a GPU, with torch and transformers, after `evidence_model fit` (for the all-of-train row): `python -m kvroute.predict.evidence_neural --out archive/preliminary/results/evidence_neural_dev`. About 1 h on an M3 Pro, mostly the three fine-tunes; model scores are cached under `kvroute/data/predict/neural/`, so a rerun takes 2 minutes |
| Test split, 5% and 20% | On a 48 GB pod: `RUNBOOK.md` (`STUDY=test05`, then `STUDY=test20`; ~1.5 h of fits, then ~3 h per study on an A40). Then, on a laptop, with `R=kvroute/data/test_runpod_2026-12-03/recompute`: `python -m kvroute.labels.rebuild "$R/labels_test05_convfinqa.src.jsonl" "$R/labels_test05_convqa.src.jsonl" --out results/test05_2026-12-03` (and `test20`; the committed reports' paired comparisons come from its `--compare` flags). This reproduces both reports exactly from the records (checked 2026-12-05) |
| The dev winners on all of test | On 8 A40 pods: `RUNBOOK.md` (`STUDY=fulltest`; staging fits RaReCache's per-benchmark basis on pod 0; ~16 h). Then, on a laptop, with `R=~/fulltest_results`: the `python -m kvroute.labels.rebuild` command in the runbook's step 6, `--out results/fulltest_2026-12-06`. The rows marked + in its section add `--compare recompute_split25:recompute_precisexenc --compare recompute_split25:recompute_precisetrees --compare recompute_precisetrees:recompute_precisexenc` |

## Predictor numbers used above

The sections above number the evidence predictors as the (now removed) TODO.md did:
1 gradient-boosted trees (`recompute_predicted`); 2 trees + dense-retriever and zero-shot
cross-encoder scores (offline); 3 fine-tuned cross-encoder inside the trees (`recompute_xenc`);
4 the 3B's attention (`recompute_attn`); 5 a probe on the 3B's hidden states (offline);
6 trained on outcomes (not tried); 7 relevance × RaReCache's score (not tried); 8 the split budget
(`recompute_split<P>`); 9 a per-turn router among selectors (`predict/selector_router.py`; captures
nothing); 10 small and precise (`recompute_precise{trees,xenc}`); 11 rebuild only when confident
(not tried). Router commands in the Reproduce table run from the tag `archive/router-in-package`.
