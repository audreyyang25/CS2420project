# Which part of a translated cache to recompute: the iteration log (2026-11-30 → 2026-12-04)

This log follows one line of work from its first question to the full-dev result, so that each
decision can be explained later: what we asked, what we decided and why, what came out, and what it
told us. The numbers come from RESULTS.md (each step names its section); the design documents are in
`docs/superpowers/specs/`, and the plans in `docs/superpowers/plans/`. Branch `fulldev-selectors`
holds all of it (it merges `evidence-recompute`, `evidence-3b-probe`, `predictors-dense-xenc` and
`split-router`).

**The setting throughout:** a conversation switches from Llama-3.2-3B to Llama-3.1-8B. The 8B receives
the 3B's KV cache through a ridge translator, which is fast but lossy. A *selector* chooses which part
of the history the 8B recomputes exactly; the rest stays translated. Every result is the 3B → 8B pair,
`src` rollout (the history holds the 3B's own answers), on ConvFinQA, CoQA and QuAC, scored as
**loss** = cold accuracy − condition accuracy, in points, with 95% intervals that resample whole
conversations, plus KL to cold and time to first token (TTFT) against cold.

## The paper this serves

The paper bridges three ideas (archive/PLAN_final_report.md, branch `plan-final-report`): cache transfer
between models (KV-Lingo, Heo et al.), per-turn routing under a budget (MTRouter), and recomputing
only part of a translated cache (RaReCache). This log is the third leg: **which part to recompute**,
and at what cost. Its result becomes a handoff option the router can choose, so its output feeds the
router directly.

## Timeline at a glance

| date | step | question | answer |
|---|---|---|---|
| 11-30 | rebuild study (Ben) | how much, and which part, of a translated cache to recompute? | the last 64–128 tokens recover most of the loss for a few ms; the template's special tokens matter |
| 12-01 | evidence study (Audrey) | is it *which* tokens, or just how many? | which: the annotated evidence beats random spans of the same size by 8–13 points, and recency on CoQA/QuAC |
| 12-01 | BM25 retrieval | can we find the evidence without annotations, cheaply? | offline it finds 0.43 / 0.40 / 0.18 of it; on the GPU it does not beat recency |
| 12-01 | learned trees ranker (Audrey) | does a model trained on the annotations find it? | offline 0.82 / 0.55 / 0.33; on the GPU at 20% it ties recency and RaReCache |
| 12-02 | one-pass rebuild + timing | what does a scattered selection cost in TTFT? | in one pass every selector at 20% costs the same, 0.74–0.81× cold |
| 12-02 | split budget + per-turn selector router (Ben) | spend the budget on special tokens + recency + ranker? choose per turn? | split25/50 have the lowest KL; per-turn choice captures nothing |
| 12-02 | 3B-attention ranker, offline (Katherine) | does the 3B's own attention find the evidence? | yes: coverage 0.85 / 0.86 / 0.51 inside the trees (GO) |
| 12-02 | dense / cross-encoder rankers, offline (Wency) | do rankers that read the words find it? | yes: 0.84 / 0.76 / 0.42 inside the trees |
| 12-02 | attention selector on the GPU, 5% and 20% (Katherine) | does the offline gain become a handoff gain? | not significantly, on 30–60 conversations; and it is slow (0.88–1.15× cold) |
| 12-04 | **every selector on all of dev** | with intervals tight enough to tell them apart, which wins? | **`split25` and "small and precise" beat recency on all three benchmarks** |

## Step by step

### 1. How much to recompute, and where (2026-11-30, Ben; RESULTS "Rebuilding part of a translated cache")

- **Question.** Translation loses 12.3 / 5.6 / 5.6 points (ConvFinQA / CoQA / QuAC). Does recomputing part of the history exactly repair it, and which part?
- **Decision.** Sweep `hybrid_N` (recompute the last N tokens) and `recompute_<segment>` (system prompt, dialogue, questions, answers, the template's special tokens) on 60 / 30 / 30 dev conversations, one dedicated A40, median-of-5 timings.
- **Result.** The last 64–128 tokens recover most of the loss on ConvFinQA (indistinguishable from cold at 128) for a few milliseconds of TTFT; on CoQA/QuAC, KL falls but the score gain is not significant. The template's special tokens, 1.5–8% of the history, are worth about 6 points on ConvFinQA on their own. Translation itself costs 45–78 ms, so even translating everything reaches only 0.59–0.71× cold at these short histories.
- **What it told us.** Partial recompute works and is cheap in one pass; the open question became *which* tokens, since the design could not separate "recent" from "the dialogue".

### 2. Which tokens: the annotated evidence (2026-12-01, Audrey; "Recomputing what the annotators marked")

- **Question.** Is the gain about which tokens, or how many?
- **Decision.** Use each dataset's human annotations (CoQA rationales, QuAC answer spans, ConvFinQA `gold_inds`) as `recompute_evidence`, against a random span of the same size (`decoy`) and the same number of recent tokens (`recent`).
- **Result.** Random spans recover nothing (decoy ≈ translated). The evidence beats recency at equal size by 6.4 (CoQA) and 12.6 (QuAC) points, and beats cold on QuAC, at 2–5% of the history. On ConvFinQA recency ties it on score with half its KL. A pointer check showed an exact span pulls the answer only toward the *right* text.
- **What it told us.** There is a ceiling well above recency on CoQA/QuAC, and reaching it means predicting the evidence from the question. This set the agenda: build predictors of the evidence (TODO.md predictors #1–#9).

### 3. Predicting the evidence: BM25, then trees (2026-12-01, Audrey; "Finding the evidence without annotations", "BM25 against recency on the GPU", "A ranker trained on the annotations", "Selectors at 20%")

- **Decision.** Start with the cheapest predictor (BM25 over sentences / table rows), then a gradient-boosted trees ranker on ~30 pre-answer features, trained on the train split's annotations. Gate on offline coverage first (no GPU), then run on the GPU at the same budget as the others.
- **Result.** BM25 finds 0.43 / 0.40 / 0.18 of the evidence offline and does not beat recency on the GPU. The trees find 0.82 / 0.55 / 0.33 offline; on the GPU at 20% they tie recency and our RaReCache reimplementation, and none of the differences is significant (30–60 conversations). The evidence at 2–5% still beat every selector at 18% on CoQA/QuAC.
- **What it told us.** Better offline coverage was not turning into accuracy, and 30–60 conversations could not resolve differences of 1–3 points. Precision (finding exactly the right units) looked like the bottleneck, not budget.

### 4. Cost: one-pass rebuild (2026-12-02, Audrey; "Time to first token at 20%, rebuilt in one pass")

- **Decision.** Rebuild every selected position in one forward pass (`rebuild.single_pass`) instead of one per span, and put the selector's own compute inside the TTFT clock.
- **Result.** At 20%, every selector costs the same TTFT as recency (0.74–0.81× cold); the selection itself costs 1–2 ms for the trees.
- **What it told us.** Selectors now compete on accuracy at equal cost, as long as the selector itself is cheap. Every later run uses one-pass rebuilds and times the selector.

### 5. Splitting the budget; choosing a selector per turn (2026-12-02, Ben; "Splitting the 20% budget, and choosing a selector per turn")

- **Decision.** `recompute_split<P>`: spend the budget on the special tokens first, then P% on recent tokens, then the ranker's units. And a per-turn router choosing among selectors.
- **Result.** `split25` / `split50` had the lowest KL of any 20% selector; the special tokens alone explain about half the ranker's KL gap to recency. The per-turn router captured nothing beyond chance: the oracle's headroom is mostly noise from greedy decoding.
- **What it told us.** Use one fixed selector per budget, and keep the special tokens and the recent tail whatever else is chosen. Whether `split25` beat recency on *accuracy* was again unresolved at this sample size.

### 6. Rankers that read: the 3B's attention and a cross-encoder, offline (2026-12-02, Katherine and Wency; "Rankers that read the 3B's attention", "Rankers that read the words")

- **Decision.** At switch time the 3B holds an exact cache, so reading the question through it is cheap: record its question → sentence attention (672 heads), learn which heads to trust on the train annotations, and feed that score to the trees (predictors #4, #5). In parallel, a dense retriever and a cross-encoder fine-tuned on the annotations (predictors #2, #3).
- **Result.** Both beat the trees offline. Attention inside the trees: 0.85 / 0.86 / 0.51 coverage; top unit is evidence 0.90 / 0.86 / 0.49. Cross-encoder inside the trees: 0.84 / 0.76 / 0.42. The useful attention heads sit in layers 12–15.
- **What it told us.** The rankers were now much more precise offline. The question became whether that turns into handoff accuracy, and at what serving cost.

### 7. The attention selector on the GPU (2026-12-02, Katherine; "The 3B's attention as a selector on the GPU")

- **Decision.** Run the attention ranker live as `recompute_attn` at 5% and 20%, beside recency and the trees, with its selection time inside TTFT.
- **Result.** At 5% it had the smallest loss of the deployable selectors, but no difference from recency was significant (30–60 conversations); at 20% it fell behind recency on ConvFinQA. Its reading of the question costs 41–44 ms per turn, putting TTFT at 0.88–1.15× cold.
- **What it told us.** Two things. The intervals were too wide to settle anything at this sample size. And a selector that needs a neural pass per turn must earn its time.

### 8. Every selector on all of dev (2026-12-03 → 12-04; "Every selector on all of dev")

- **Decision.** Settle the comparison with narrow intervals: every selector the team built, plus two new ones, on all of dev. The design decisions (spec D1–D11):
  - **D1 one budget, 20%:** comparable with every earlier run; a second budget would cost ~65% more.
  - **D2 ten conditions:** cold, translated, evidence (ceiling), recency, trees, `split25`, attention, cross-encoder, and "small and precise" with each ranker.
  - **D3/D4 the cross-encoder (`recompute_xenc`) run live:** Wency's best offline ranker, never yet on the GPU. Its query reads the 3B's own previous answer, never gold, and its compute is inside TTFT; an offline lookup table would have measured neither.
  - **D5/D6 "small and precise":** the special tokens + the last 64 tokens + the ranker's top 2 units, with no percentage budget. It tests precision over size, which the evidence ceiling (2–5% beating 18%) suggested. The ranker is a setting, so it ran with both the trees and the cross-encoder.
  - **D7 fit once, on the laptop:** the laptop's library versions match the pods exactly, so one checksummed archive is copied to every pod. No pod waits on a fit, and every shard uses identical models.
  - **D8–D11 full dev, sharded:** about 125 A40-hours, which does not fit on one GPU. Sharding over 8 pods made it one night, for the same cost.
- **Engineering decisions made along the way, and why:**
  - **Reviews before GPU time.** Each task had a spec and quality review, and the whole branch a final review. They caught, before any money was spent:
    - a version check that would have rejected every pod (`torch 2.14.0+cu130` vs `2.14.0`);
    - a model (bge-small) missing on the offline pods;
    - a watcher that could never see a shard finish;
    - a watchdog that would have killed SSH on the pods;
    - a laptop sleep that would have ended monitoring.
  - **Fail closed.** A per-turn selector error is a skipped turn, never an aborted shard; a broken model stops a shard at startup, before any labelling; the archive is verified by checksum on every pod.
  - **One shared network volume** (CA-MTL-1, the only data center with A40s and network volumes) instead of one disk per pod, so the 2 GB translator is uploaded once, not 8 times. Each shard writes only its own results folder.
  - **The shard count is a setting:** availability was low, and the run had to fit whatever number of pods Runpod could give. It got 8.
  - **A 5-conversation smoke run on one pod before the other 7** (all 10 conditions, zero unexpected skips, every selector timed), so a bug costs one pod's time, not eight.
- **Result** (1,841 / 20,285 / 14,356 turns; loss vs cold):

  | | ConvFinQA | CoQA | QuAC | TTFT / cold |
  |---|---|---|---|---|
  | recency | 2.4 | 2.0 | 2.3 | 0.74–0.80 |
  | `split25` | −0.3 | 1.4 | 0.8 | 0.77–0.84 |
  | small & precise (trees) | 0.9 | 0.8 | 0.9 | 0.70–0.92 |
  | small & precise (xenc) | 0.3 | 0.4 | 0.7 | 0.81–1.02 |
  | cross-encoder at 20% | 2.6 | 0.6 | 0.7 | 0.88–0.95 |
  | attention at 20% | 2.3 | 0.5 | 0.1 | 0.97–1.15 |
  | evidence (ceiling) | −0.3 | −1.1 | −1.8 | 0.63–0.74 |

  `split25` and both "small and precise" variants beat recency significantly on **all three** benchmarks (e.g. `split25` +2.7 / +0.6 / +1.5; precise-xenc +2.2 / +1.5 / +1.7). The rankers alone at 20% beat recency only on CoQA/QuAC. The neural rankers cost far more TTFT for gains the trees-based selectors match. "Small and precise" rebuilds 27% of a CoQA history, more than the budget.
- **What it told us.**
  1. **Recency was never unbeatable; the earlier samples were too small to show it.** Gains of 0.6–2.7 points need thousands of turns.
  2. **The template's special tokens plus the recent tail are the essential base.** On ConvFinQA, only selectors that keep them beat recency.
  3. **Above that base, a cheap ranker's units add the rest.** The trees match the neural rankers within about 0.5 points, at a fraction of the cost.
  4. **The neural rankers do not pay for themselves as live selectors at these history lengths** (cold 117–196 ms). The 3B-attention result is a negative result for the paper: attention restricted to the document does find the evidence offline (against RaReCache's claim), but reading it costs more time than it saves here.
  5. **The ceiling is still 1.7–4.0 points above:** choosing precisely still has room.

## What this informs for the rest of the project

1. **The test run (Friday night).** Freeze the selectors on dev, then run test once:
   - **`split25`:** the best value, cheap, and wins on all three;
   - **small-and-precise with the trees:** the cheapest on ConvFinQA, near cold everywhere;
   - recency, translated, cold and the evidence ceiling as references;
   - optionally **small-and-precise with the cross-encoder**, as the most accurate.

   Report "small and precise" with its rebuilt share, since on CoQA it is not an equal-budget comparison. Drop the 3B attention and the cross-encoder at 20% from test: they are dominated on cost.
2. **The router.** These selectors become handoff options next to warm / resume / cold / translated, priced by their measured TTFT and their predicted loss. The finding that per-turn selector choice captures nothing (step 5) means the router should choose *whether to switch and to which model*, then use the one fixed selector, not choose among selectors per turn. The router's records still need relabelling on one GPU type, in both directions, with these handoffs (archive/PLAN_final_report.md §8).
3. **The budget unit** is still open: token pricing with a cached discount, or GPU time. The full-dev TTFT ratios are the latency side of it.
4. **The paper's claims, as these results support them:**
   - partial recompute of a translated cache, choosing the template tokens + recent tail + a cheap evidence ranker, recovers almost all of translation's loss at 0.70–0.84× cold's TTFT, significantly better than recency (RaReCache's setting has no question to read);
   - question-aware selection beats a question-blind one only once the template tokens are kept;
   - neural rankers that read the question are precise but too slow to serve at these lengths;
   - the evidence ceiling bounds what any selector can gain.
5. **Caveats that carry into the paper:**
   - selection was made on dev, so test decides the reported numbers;
   - the rankers were trained with the gold previous answer, while live they read the 3B's own;
   - QuAC's evidence is its answer span (an upper bound);
   - short histories, so translation's own cost dominates TTFT, and the saving should grow with length (Exp 3a);
   - one GPU type (A40) and one seed;
   - the 3B and 8B score nearly the same, so there is no capability gap on this pair.
6. **Operations, for the next GPU runs.** Reuse what worked:
   - the shared CA-MTL-1 volume `ill_green_firefly` (models, benchmarks and translator already staged);
   - `fulldev_stage.sh` / `fulldev_deploy.sh` / `fulldev_poll.sh`, with `NSHARD` set to the pod count;
   - a smoke run on one pod before the rest;
   - expect about 14 s per CoQA/QuAC turn for 10 conditions on an A40. The ETA was underestimated by about 5 hours: CoQA conversations average about 14 labelled turns, and QuAC turns run slower.
   - The night cost about $85 for 8 pods.
