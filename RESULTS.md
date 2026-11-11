# Transferring KV Cache for Multi-Turn Model Routing: preliminary results

Run 2026-10-27 on one NVIDIA H200 (143 GB, driver 595.91, Runpod secure cloud, pod `5bqtkhmlgrlub4`).
Software: torch 2.13.0+cu130, transformers 5.19.0, vLLM 0.32.0. Seed 0 everywhere. Every run's full config and
environment are in `results/*_config.json`; raw logs are in `results/logs/`.

| Experiment | Headline | Plot |
|---|---|---|
| 1. TTFT cost of switching | Escalating to 70B mid-conversation at a 32k-token history costs **6.57 s** TTFT, vs **0.08 s** if the 70B already had the history cached (**81×**). At 8k: 1.21 s vs 0.044 s (28×). | `plots/exp1_ttft_vs_length.png` |
| 2. Prefill caused by switching | With a simple escalation heuristic on BFCL tool-use traces, **28%** of estimated prefill latency is caused by switches (17% of prefill tokens). Random switching at p = 0.1–0.5 per turn: **47–70%** (BFCL), **23–43%** (ultrachat). Free transfer would remove all of it. | `plots/exp2_switch_fraction.png` |
| 3a. KV translation (3B → 8B) | Fully translated history keeps **88%** of the history's benefit (KL to cold 0.045 vs 0.39 with no history; top-1 agreement 93.9% vs 82.8%), and translating is **4.2–6.8× faster** than 8B prefill at 2k–8k tokens. | `plots/exp3_ppl_by_condition.png`, `plots/exp3_layer_r2.png` |
| 3b. Predicting when transfer is safe | Transfer quality varies **~6×** across conversations (KL p10 0.015 → p90 0.091 nats/token). A **64-token tail probe** predicts bad transfers with **AUROC 0.81** [0.75, 0.86] (random 0.55). Gating to 75% of conversations keeps **68%** of the maximum prefill-time saving at **55%** of the full-transfer quality loss (random: 73% / 69%; oracle: 78% / 46%). | `plots/exp3b_gating_curve.png`, `plots/exp3b_loss_hist.png` |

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

Values are median TTFT in seconds; full table with p90 in `results/exp1_ttft_summary.csv`.

- Prefill throughput is 6.7–7.0k tokens/s for the 70B, falling to 5.0k at 32k. The 8B does 40k tokens/s, falling to 26.6k at 32k.
- A switchback costs roughly the missed segment, not the whole history. At 32k, missing 2k tokens costs 0.64 s on the 70B.
- Fitted latency model (`results/exp1_prefill_model.json`), used by Exp 2: TTFT = a + b·n + d·n·(c + n/2), with n tokens prefilled on top of c cached. Median relative error is 2.6% for the 70B and 14% for the 8B, where fixed overhead dominates the short points.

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

The always-small and always-large baselines have 0% by construction. Full table: `results/exp2_summary.csv`.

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

ΔNLL on the reference text could not separate the k values, because its noise (±0.03) exceeds the differences between them. KL to the cold-prefill distribution does separate them, so k was **selected by KL** (decision recorded; diagnostic in `preliminary_experiments/exp3_kv_translate/diag_ksweep.py`, `results/exp3_ksweep_diag.json`). k = 1 is clearly worse, as expected.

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

\* Only conversations with ≥ 1,056 history tokens, so this NLL is not comparable across rows. On the 113 conversations that have every condition, the order is the same; see `results/exp3_quality_summary.csv`.

- Full translation recovers 95% of the no-history → cold NLL gap and 88% of it in KL.
- The shuffled-cache control is far worse than having no history, so the gain comes from this conversation's content, not from having any cache at all.
- Hybrid recompute closes the remaining gap smoothly: 1,024 recomputed tokens reach a KL of 0.008.
- Greedy samples: `results/exp3_samples.md`. In the first sample, full translation produces exactly the cold-prefill continuation, while no-history says it has no context.

**Timing** (HF transformers, bf16, batch 1). Translation is RoPE strip, all 32 layer maps and RoPE re-apply into a DynamicCache, given the 3B's existing cache:

| history | 512 | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|
| translate | 13.6 ms | 13.6 ms | 14.0 ms | 20.4 ms | 37.2 ms |
| 8B prefill | 18.4 ms | 31.0 ms | 59.4 ms | 120.8 ms | 254.4 ms |
| speedup | 1.4× | 2.3× | 4.2× | 5.9× | 6.8× |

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
- **Secondary:** ΔNLL, i.e. NLL(translated) − NLL(cold) on the reference turn, as originally specified. It is reported in full in `results/exp3b_predictors_nll.csv` and `plots/exp3b_*_nll.png`.
- **"Bad transfer":** the top quartile of loss.
- **Signal rules:** every signal uses only the history. Each signal's "higher = worse" direction was fixed in advance, so an AUROC below 0.5 means the signal points the wrong way. CIs come from 2,000 bootstrap resamples. The logistic regression is 5-fold cross-validated, split by conversation.

**How much does it vary?** (KL, n = 300) Mean 0.045, median 0.032, p10 0.015, p90 0.091, max 0.69 nats/token. 18% of conversations exceed 2× the median, and the worst 10% account for 31% of the total loss.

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

The tail probe is not a proxy for history length: its partial Spearman correlation with loss, controlling for history length, is 0.57.

**Gating** (`plots/exp3b_gating_curve.png`). Conversations are sorted by predicted risk; the safest fraction is transferred and the rest fall back to cold prefill. Time saved per conversation = 8B prefill time − translation time, both fitted from the timing table. Probe signals pay their N-token recompute on *every* conversation.

| transfer fraction | oracle (speedup kept / loss incurred) | random | tail probe rel. L2 (N = 64) | CV logistic regression |
|---|---|---|---|---|
| 50% | 54% / 23% | 47% / 46% | 44% / 32% | 41% / 31% |
| 75% | 78% / 46% | 73% / 69% | 68% / 55% | 68% / 53% |
| 90% | 93% / 69% | 89% / 87% | 82% / 76% | 81% / 76% |

**Filled-in headline:**
- Transfer quality varies by **~6× across conversations** (p10 → p90 of KL), and the worst 10% carry 31% of the loss.
- **The 64-token tail probe** predicts bad transfers with **AUROC 0.81** [0.75, 0.86].
- **Gating at 75% transferred** keeps **68%** of the speedup at **55%** of the quality loss, versus 69% of the loss for random gating at a similar speedup. That captures about 60% of the oracle's improvement over random.

**Caveats; read these before presenting**
- **The headline depends on KL as the quality measure.** With the originally specified ΔNLL on the reference turn, prediction is weak:
  - best signal: CV logistic regression, AUROC 0.67 [0.60, 0.74];
  - 64-token probe: 0.62 [0.54, 0.69];
  - all others overlap random.

  This is consistent with ΔNLL being dominated by noise from the reference text: 35% of conversations have *negative* ΔNLL, and its coefficient of variation is 5.6. It is still a real limitation, since KL measures deviation from the 8B's own cold behavior, not task quality.
- **The probe's cost cuts into the saving.** It is charged at 64/L of the 8B's prefill time, which is large here because histories are short (median 858 tokens). The cost shrinks for long histories, where transfer matters most.
- **Scope:** one model pair, one domain (ultrachat), 300 conversations, top quartile = 75 "bad" ones.
- **Gating time is modelled**, from the timing fit and 8B prefill in HF transformers, not measured end to end.

## Reproduce

All commands run on the GPU pod. `setup_pod.sh` installs everything (it needs `HF_TOKEN`).

| Step | Command |
|---|---|
| Exp 1 | `bash preliminary_experiments/exp1_ttft/run_exp1.sh both`, then `python preliminary_experiments/exp1_ttft/analyze_exp1.py` |
| Exp 2 | `python preliminary_experiments/exp2_traces/simulate.py` |
| Exp 3 | `cd preliminary_experiments/exp3_kv_translate && python smoke_checks.py && bash run_full.sh && python analyze_exp3.py` |
