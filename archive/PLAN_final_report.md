# Plan for the final report (written 2026-12-03, due 2026-12-10)

> **Superseded in part (2026-12-05).** Its successor task list was removed on 2026-12-10 (see git history). Since this was written:
> every branch is merged into `main`; `recompute_xenc` and "small and precise" exist; all of dev ran
> (2026-12-04) and reversed section 3's "no selector beats recency" (`split25` and small and precise
> beat it on all three benchmarks); and the router is set aside (`archive/router/`), so the claim in
> section 1, the router steps in sections 5 and 8 (5, 7, 9) and the budget-unit decision no longer
> apply. No larger model pair will be run: the missing capability gap is a stated limitation. Read the rest as the 12-03 record.

Katherine's planning notes after the presentation. They cover: what the paper claims and whether it
is new, where the project stands, what is missing for that claim, and the steps for the last seven
days. Numbers come from RESULTS.md (on `main` and the branches named) unless said otherwise.

## 1. What the paper claims

The paper bridges three lines of work:

| idea | from | what it gives us |
|---|---|---|
| cache transfer between models | KV-Lingo (2609.32610); Heo et al. (our ridge); the closed-form transfer of 2608.03893 | switching models need not re-read the history: translate the source's KV cache (our ridge) |
| routing per turn under a budget | MTRouter (2604.23530) | choose which model answers each turn, under a cost budget |
| recomputing only part of the cache | RaReCache (2610.11358) | repair a translated cache by recomputing a chosen fraction exactly |

**Claim to make, worded so it holds:**
> The first per-turn router whose action is a pair: **which model**, and **how the history reaches it**
> (warm, resume, cold, translated, or translated with a chosen part recomputed). It works under a
> budget, uses predicted handoff quality, and is evaluated with **measured** quality and TTFT on
> multi-turn benchmarks.

## 2. Is it new? (web search, 2026-12-03; not an exhaustive review)

> **2026-12-06:** for the claim without the router, a later novelty check (2026-12-06, in git history) adds two
> qualifiers to the rows below: RaReCache's single-turn prompts do include the question (its score just
> cannot relate the history to a question that arrives after the handoff), and it already rebuilds
> scattered positions in one pass, so the one-pass rebuild in section 3 is not a contribution.

As far as we found, yes, in the form above. Nearest work, and how we differ:

| paper | what it does | what it lacks |
|---|---|---|
| **Unified AI Gateway** (2609.06940) | chooses a model and a "KV cache action" (cross-model mapping included) under quality, latency and cost | a framework with an analytical simulation only: no measured translation quality, no selective recompute, no multi-turn benchmark. **Closest; reviewers will raise it.** Hence "measured" and "per turn" in the claim |
| **CacheBridge** (2609.00891) | translates caches at handoff, multi-turn CoQA | picks a handoff path for **speed**, not quality. Its future work asks to "jointly optimize model routing, cache retention and handoff scheduling across turns": cite it for the gap |
| **QARS**, "Quality-Aware Cross-Model Computation Reuse" (2610.05285) | online reuse decisions with quality learned along the way | theory, tested semi-synthetically; no per-turn routing |
| MultiTurnRoute / CoR (2611.10848), CarbonRouter (2610.35230), Switchcraft (2605.07112), "Whose Turn Is It?" (2610.19292) | routers that price the lost cache or the cost of recomputing | never translate a cache: switching still means a cold re-read |
| KV-Lingo, Heo et al., 2608.03893 | translation | no router |
| MTRouter | per-turn routing under a dollar budget | cache treated only qualitatively; never measures latency |
| RaReCache | partial recompute of a translated cache | single-turn tasks, no router, never reads the question |
| RelaxKV (2609.33503), Budgeted Cache Repair (2610.02233) | choose what to recompute from the query | within one model, not across models |

Check again before submitting: arXiv moves fast.

## 3. Where the project stands

**Selectors** (what part of a translated 3B → 8B cache to recompute; dev, 30–60 conversations per
benchmark, A40, median-of-5 timings, one-pass rebuild):
- **No selector significantly beats recency on accuracy**: trees ranker, BM25, RaReCache (Audrey),
  dense / cross-encoder rankers (Wency, offline only), split budgets (Ben), 3B attention (Katherine).
- **The annotated evidence at 2–5% of the history is the ceiling.** It beats every selector at 18% on
  CoQA/QuAC by 3–9 points. The open problem is choosing precisely, not recomputing more.
- **3B attention:** offline coverage 0.54 → 0.86 on CoQA, but live it never significantly beats
  recency. Its 41–44 ms selection cost puts TTFT at 0.88–0.98 of cold's (above cold on CoQA).
- **Ben's per-turn selector router** gains nothing over a fixed selector.
- In one pass, every selector at the same budget costs the same TTFT (0.74–0.81× cold at 20%),
  except the attention selector, whose reading of the question adds 41–44 ms.

**Router** (`route/`, 2026-11-22, Katherine; preliminary, 40 test conversations):
- `ours` cuts TTFT by about a third at equal F1 against the cold-switch router, through `resume`.
- **Always small (3B) is not beaten**: on CoQA/QuAC the 3B scores higher than the 8B.
- Never picks `translated`; the per-turn predictor changes nothing; the oracle has ~0.10 F1 headroom.

## 4. What is missing for the claim

1. **The router has never seen a selective-recompute handoff.** Its records (3B ↔ 8B, CoQA/QuAC,
   train 40 / dev 20 / test 20 conversations, both directions and rollouts) hold only warm, resume,
   cold, translated, text and hybrid_64/256. The `recompute_*` selectors live on other branches,
   in dev records, in the 3B → 8B direction only.
2. **Its timings cannot be mixed with the selectors'.** The router's records are single-shot H200
   readings (RunMeta 2026-11-23 04:45Z, before the median-of-5 fix); the selector records are
   median-of-5 on an A40. Relabel on one GPU type.
3. **No capability gap on 3B ↔ 8B.** The 3B scores higher on CoQA/QuAC, and ConvFinQA's gap is
   +5.3 [−0.6, 11.2]. With nothing gained by switching up, "is the switch worth it" mostly answers no.
4. **The budget is undefined** (the open μ question).
5. **Nothing has run on test** for the selectors.
6. **No paper draft.**

## 5. The team's next-steps list, annotated

| item | comment |
|---|---|
| Run cross-encoder and 3B attention on full dev, recomputing their selected evidence | Agreed on running both. Full dev does not fit on one GPU (section 6); either shard it over ~8 pods or take ~150 conversations per benchmark. **The cross-encoder needs code first**: Wency's branch has it as an offline ranker only, with no `recompute_xenc` condition (section 7) |
| Create one new selection method: top selection + most recent tokens | **Ben already has this**: `recompute_split<P>` on `split-router` (special tokens first, then P% recency, the rest from the ranker; split0/25/50 ran at 20% on dev; split25/50 have the lowest KL, no accuracy gain over recency). A genuinely new variant is TODO #10, **"small and precise"**: only the ranker's top 1–2 units (a fixed count, not a budget share) plus the recent tail |
| Run the best selectors on the test split | Agreed. Test is what the paper reports, so it deserves the larger sample |
| When do we choose to switch to a different model? Train a router to switch only when the predicted gain is worth the time | Agreed, reworded: the router **already exists** and already weighs predicted quality against latency and model cost per turn. It only chooses among warm / resume / cold / translated / hybrid. **Next: add the selective-recompute handoffs and a budget, and retrain it**, so it decides both whether to switch and how to hand off. That is the bridge |
| Missing from the list | the budget definition, the router's relabel run, the paper draft |

## 6. Why full dev does not fit on one GPU

Dev holds 691 ConvFinQA, 1,421 CoQA and 2,314 QuAC conversations. At the rates the attn05 run
measured on one A40:

| | conversations | turns each | turns | s / turn | hours |
|---|---|---|---|---|---|
| ConvFinQA | 691 | ~2.7 | ~1,900 | ~9.6 | ~5 |
| CoQA | 1,421 | ~12.9 | ~18,300 | ~7.7 | ~39 |
| QuAC | 2,314 | ~6.5 | ~15,000 | ~7.7 | ~32 |
| **total** | | | **~35,000** | | **~76** |

- **Why ~8 s per turn:** about 6 conditions, and for each the 8B builds the cache 7 times for the
  timing median (2 warmup + 5 repeats), **decodes the full answer** (up to 512 tokens on CoQA/QuAC),
  then runs the KL pass and the gold-answer pass. The decoding dominates, so turning off the timing
  repeats would save maybe a third.
- **How it could fit:** `labels/run.py --shard i/n` lets ~8 A40 pods share it in ~10 h, for roughly
  $30–40 at ~$0.40 per A40-hour. The costs are coordination (8 pods to set up, watch and collect)
  and needing 8 A40s free at once. All pods must be A40s, or the TTFTs are not comparable.
- **Is it worth it?** Dev is for choosing; the paper reports test. Full dev narrows the intervals
  ~5–7× (enough to settle recency vs `split25`); 150 per benchmark narrows them ~2×, about 7 h on
  one A40. If we pay for scale, a larger test run is probably the better use of it.

## 7. Do we need to merge branches?

Not necessarily into `main` for one GPU run, but **yes into one branch**:
- `recompute_attn` is on `evidence-3b-probe`, `recompute_split*` on `split-router`, and the
  cross-encoder ranker on `predictors-dense-xenc`. A run comparing them needs all three on one branch.
  All three start from Audrey's `evidence-recompute`, so the conflicts are mostly RESULTS.md
  and `labels/run.py` (three people's changes: merge with care).
- **`recompute_xenc` does not exist yet.** Write it like `recompute_attn`: load the cross-encoder on
  the GPU, score the units at switch time, and count that time in TTFT. About half a day.
- **The router needs the `recompute_*` conditions in its schema**, so it needs the same merge.
  Merging everything into `main` once now is simpler than a throwaway integration branch merged
  again later.

Branches ahead of `main` (2026-12-03): `evidence-recompute` (Audrey, 23), `predictors-dense-xenc`
(Wency, 26), `split-router` (Ben, 29), `evidence-3b-probe` (Katherine), `kv-rebuild` (Ben, 6),
`convfinqa-pilot` (Ben, 8), `timing-repeats` (Wency, 7; check whether it is already superseded).

## 8. The plan (7 days)

**Day 1: decisions and merge**
1. **Budget**, the MTRouter way, in a unit that sees the cache. Proposal: cost per turn = prefill
   tokens × model price + decode tokens × model price, with cached tokens at a discount (as the API
   pricing these papers cite does: cached input at 10% of the standard price). Translated and
   recomputed tokens then count in the budget, not only in latency. Report quality against budget,
   sweeping the budget. This is the bridge in one plot.
2. **Merge all branches into `main`**, one owner, with a heads-up to the team.
3. **Write `recompute_xenc`**, and the "small and precise" selector if we keep it.

**Night 1 (GPU): choose the selectors on dev**
4. Cross-encoder, attention, `split25` and "small and precise", beside recency and the trees, on
   ~150 conversations per benchmark (or full dev, sharded). Pick the best one or two.

**Days 1–2 (laptop): router code** (Katherine: `route/` is hers)
5. Let the router offer `recompute_*` handoffs. `route/table.py` already keys on the condition name;
   the work is the handoff filters, the per-condition latency fit, ℓ̂ from Part B, the
   budget-constrained policy and the frontier plot.

**Day 3 (GPU): test, once**
6. The chosen selectors on **test**, larger sample.
7. **Relabel the router's conversations on one GPU type**, median-of-5 timings: train 40 / test 20
   for CoQA and QuAC, both directions, both rollouts, with the frozen handoff menu (warm, resume, cold,
   translated, recency and the chosen selector at ~5% and 20%) on `src`. Roughly 10–12 A40-hours.
   For 8B → 3B, recency and `split*` work as they are; the attention selector cannot (it reads the 3B
   as the source).
8. Report 3B ↔ 8B as saving cost and TTFT at equal quality, and state that the pair has no
   capability gap.

**Days 3–4: results**
9. Simulator on test: quality against budget and against TTFT for `ours` (every handoff),
   `mtrouter_cold` (cold switches only), MTRouter's own estimator, always small / always large, and
   the oracle. The key comparison is `ours` vs `mtrouter_cold`: pricing the handoff is the
   contribution.
10. The selector head-to-head on test (recency vs the chosen selector vs RaReCache vs the evidence
    ceiling) as the RaReCache section.

**Days 4–6: write.** Sections follow the three ideas: translation, selective recompute (our
question-aware selectors as a negative result, attention included), routing under a budget, then the
combined router. RESULTS.md is close to paper prose.

**Day 7: buffer.** Figures, proofreading, reproducibility.

## 9. Decisions needed now

- [ ] **The budget unit:** token pricing with a cached discount (proposed), or raw GPU time?
- [ ] **The dev sample:** full dev sharded over ~8 pods (~$30–40), or ~150 per benchmark on one?
- [ ] **Who merges**, and who writes `recompute_xenc`?

## Sources

- KV-Lingo: https://arxiv.org/pdf/2609.32610
- Cross-Model KV Cache Transfer in LLM Families (closed-form linear mapping; the search lists its authors as Rouhani et al.): https://arxiv.org/abs/2608.03893
- MTRouter: https://arxiv.org/abs/2604.23530
- RaReCache: https://arxiv.org/abs/2610.11358
- Unified AI Gateway: https://arxiv.org/abs/2609.06940
- CacheBridge: https://arxiv.org/abs/2609.00891
- Quality-Aware Cross-Model Computation Reuse (QARS): https://arxiv.org/abs/2610.05285
- MultiTurnRoute: https://arxiv.org/pdf/2611.10848
- Context Is Not Free (CarbonRouter): https://arxiv.org/abs/2610.35230
- Switchcraft: https://arxiv.org/pdf/2605.07112
- Whose Turn Is It?: https://arxiv.org/html/2610.19292
- RelaxKV: https://arxiv.org/pdf/2609.33503
- Budgeted Cache Repair: https://arxiv.org/abs/2610.02233
