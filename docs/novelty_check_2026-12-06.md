# Novelty check for question-aware selective recompute (2026-12-06)

Wency, with a review agent (Claude) briefed to act as a sceptical reviewer. It replaces
`archive/PLAN_final_report.md` section 2 for the claim as it stands since the router was set aside
(2026-12-05). Sources: Papers with Code, arXiv (search, full text, citation graphs) and web search.

**How far to trust it.** RaReCache (2610.11358) and "Contiguity, Not Importance" (2609.17983) were
read in full. Every other paper was read in part or as an abstract; the table in section 2 says
which. "New" below means "not found in these searches", not "proven absent". Section 7 lists every
query. Re-run it just before submitting: five related papers appeared in the last five weeks.

## Summary

- **Still open, as far as we found:** nobody selects what to recompute in a *translated cross-model*
  cache from the *current question*, trains that selector on human evidence annotations, or
  evaluates selective recompute of a translated cache on multi-turn conversations.
- **RaReCache covers more than our notes said.** It uses the same Llama-3.2-3B → 3.1-8B pair,
  recomputes scattered positions in one pass under an attention mask, and has a sub-heading
  "Which positions matters more than how many" (§4.3).
- **Three things to stop saying:** that the one-pass scattered rebuild is a contribution; that
  RaReCache "never reads the question" without a qualifier; and "which tokens, not how many" as a
  new insight.

## 1. Verdict per contribution

| # | Contribution | Verdict | Basis |
|---|---|---|---|
| C1 | Question-aware selection for cross-model cache repair, trained on human evidence, with the annotations as a ceiling | **New as a combination**; each part has precedent | RaReCache's score is a per-token property of the mapped KV (§3.2, App. A). Query-aware selection exists within one model (ProphetKV, RelaxKV, CacheClip, SpecCache, CacheWeave, CARVE). Training on human evidence: not found; gold evidence appears only as an oracle (SAFE-KV, ProofKV) |
| C2 | Which tokens matter more than how many | **Slogan anticipated; our finding is new** | RaReCache §4.3: random 30% closes 42% of the gap, rank disagreement 79%. Budgeted Cache Repair (2610.02233) makes informed-vs-random at a matched budget its central control. Not found: human evidence at 2–5% beating every automatic selector at ~18% |
| C3 | A mixed selector (`split25`, small and precise) beating recency on all three benchmarks | **Mostly new in the cross-model setting** | Recency-tail recompute of a translated cache exists (2611.12062 §9.4, CoQA). A local window plus attention-picked blocks exists within one model (PatchKV). No cross-model mixed selector found. RaReCache reports no recency baseline |
| C4 | One-pass scattered rebuild | **Anticipated** | RaReCache Fig. 5 and App. B.4 ("recomputed query tokens attend over the entire context T via an explicit attention mask"); CacheBlend, EPIC and RelaxKV also recompute scattered tokens inside one prefill |
| C5 | Multi-turn evaluation of selective recompute on translated caches | **New** | RaReCache is single-turn (GSM8K, MMLU-Redux, ARC-C/E, LongBench-E). Multi-turn *translation* is prior work (KV-Lingo §4.7; 2611.12062), without token-level recompute. No work found using ConvFinQA |
| C6 | Comparison against RaReCache | **New** | Code "will be made publicly available upon de-anonymization and publication"; no repository found. Probably under review at ICLR (inferred from its AI-use statement) |

**The precise difference from RaReCache on C1.** Its prompts are single-turn and *include* the
question, and question tokens score high ("The question's content words score high", §4.3), so it
does recompute the question. In our setting the current question arrives after the handoff and is
prefilled by the target; it is not in the translated history, and RaReCache's score cannot relate a
history token to it.

## 2. Closest papers

| paper | arXiv / date | what it does | overlap with our claim | difference | read in full? |
|---|---|---|---|---|---|
| RaReCache, Sarkar et al. | 2610.11358, 2026-10-08 | ridge map (Heo) from a small to a large model, then recompute the top ρT positions by rank disagreement | translated cache + selective recompute; **the same 3B → 8B pair**; one pass with a mask; "which > how many"; shows attention selectors fail | single-turn; score never relates the history to a later question; map and basis calibrated per task; no recency baseline; no human-evidence oracle | **yes**, with appendices A–D |
| Contiguity, Not Importance | 2609.17983, 2026-09 | repairs a stale within-model cache after a document edit at budget K | budgeted selective recompute; compares attention, KV-deviation and structural selectors | within one model; edit staleness; a contiguous window wins | **yes** |
| SAFE-KV | 2610.15186, 2026-10 | causal-suffix repair for RAG non-prefix reuse | gold evidence as an oracle repair unit; a query-overlap selector | within one model; finds evidence-only repair insufficient | partly: abstract, §1–4, App. H |
| Budgeted Cache Repair | 2610.02233 v2, 2026-10 | a two-token draft's attention ranks rows to recompute | informed vs random at a matched budget; the unit of repair | within one model (multi-agent); not the question | partly: §1–4.1 |
| RelaxKV | 2609.33503, 2026-09 | query-attention anchors per layer, recomputed against a restricted context | query-aware recompute; tested on Llama-3.2-3B and 3.1-8B | within one model (RAG); single-turn | partly: §1–4.2 |
| ProphetKV | 2602.02579 v3, 2026-01 | user-query attention selects tokens; two-stage recompute | query-aware selection at 20% | within one model; RAG; single-turn | partly: §1–4.1 |
| CacheClip | 2510.10129, 2025-10 | a small auxiliary model's query attention picks what the target recomputes | a *different, smaller* model chooses the recompute set | the target's own chunk caches, not a translated cache | partly: abstract, passages |
| SpecCache | ACL 2026 long.859 | a small model's hidden-state norms choose the target's recompute | a small model signals the large model's recompute | RAG chunk setting | **no**: abstract and a web summary |
| CacheWeave | 2611.01735, 2026-11-01 | learned block selector on question hidden states, trained on oracles | a learned, question-conditioned selector | within one model; oracle supervision, not human labels | partly: abstract, passages |
| Hybrid-attention KV translation | 2611.12062, 2026-11-09 | translation for hybrid models; replicates KV-Lingo | **tail recompute of a translated cache on CoQA**; multi-turn transfer | recency only | partly: §3.7, §5, §9.4 |
| KV-Lingo | 2609.32610, 2026-09 | distilled linear translators; multi-turn alternation | multi-turn CoQA/QuAC translation | no token-level selective recompute | partly: targeted searches |
| PatchKV | 2609.26219, 2026-09 | edit-local window ∪ attention-selected nonlocal blocks | a mixed selector | within one model, edits | partly: abstract, §1 |
| Request Order Matters | 2610.05833, 2026-10 | document-aligned vs token top-k recompute | contiguity vs scattered recompute | within one model | abstract only |

Checked by abstract only and found not critical: CacheSmith (2610.18925), "Can KV Cache Be Reused
Across Model Updates?" (2611.14051), CacheBridge (2609.00891), CARVE (2612.01288), KVFocus,
CacheRepair, KVShareArena, BridgeKV, Baton (2611.26902), PreLat (2612.02983), PLatour (2611.06976).

## 3. Findings elsewhere that cut against ours

| Our finding | What contradicts it | How to handle it |
|---|---|---|
| Recomputing chat-template tokens recovers a lot (+6.1 points on ConvFinQA for 1.5% of the history) | RaReCache: "attention mechanisms select standard formatting tokens the map already reproduces" (§1); 0.23% of its picks fall in the template prefix (§4.3); "Recomputing template tokens shows negligible accuracy gains" (App. C) | Their map is calibrated on the same task and prompt format (App. C.1); ours is one map fitted on generic chat, whose special-token KV error is ~1.0. Tie the claim to generic calibration, and see section 5 |
| Human evidence spans are the right thing to recompute | SAFE-KV App. H: "oracle evidence-document patching reaches only 54.4% equivalence. Gold evidence labels are not causally closed cache repair units" | Within one model, with staleness downstream of a change. In translation every token carries error, which plausibly explains the difference (inferred). Expect a reviewer to cite it |
| Scattered picks are fine | 2609.17983: "scattered positions inherit surrounding staleness"; at K = 8 transplanting recovers 0.92–0.97 of the margin, recomputing 0.01–0.21. 2610.05833: "contiguity is the main factor associated with robust selective recomputation" | Claim only that *compute* depends on the count. Do not claim quality is independent of contiguity |
| Random exact spans recover nothing | RaReCache: random at 30% closes 42% of the gap | Not a contradiction (ours is at 2–5%), but state the budget beside the claim |
| The 3B's attention works as a selector | RaReCache §2.2: "Both attention selectors score below random … At ρ=0.2, attention does not pick a single question token" | Theirs is attention *received* from the last 32 query positions, last quarter of layers. Ours is question → document attention on document tokens only, with learned heads. Say so |

## 4. RaReCache as published, for a fair comparison

- **Map:** ridge per target layer and per K/V, λ = 0.01, K = 8 source layers for Llama 3B → 8B (the
  same as ours, `primary_ridge_k8`), keys de-rotated before the fit.
- **Calibration:** 128k–350k tokens from the **training split of the same task**, formatted like
  the evaluation prompts, for the map **and** the basis. Its limitations section says it needs
  task-matched calibration.
- **Score:** r = 128 for every pair; the top-r eigenvectors of the covariance of the map's
  predictions, with the reduced-rank-regression bias refit; summed over layers and K/V; one shared
  position set for all layers (top-30% overlap between layers 0.86–0.97, "0.87" in the text).
- **Budgets:** ρ ∈ {0, 0.2, 0.3, 0.4, 0.5}. Llama 3B → 8B on GSM8K: 81.7 at ρ = 0, 85.7 at 0.2,
  84.2 at 0.3, 86.4 at 0.4; the 8B alone 85.8. So translation alone loses about 4 points there.
- **Recompute:** one target pass over the selected positions, attending to all T through a mask.
  Timed as GPU-busy time on an A100; mapping 27 ms and selection 17 ms at T = 2,048.
- **Pairs and tasks:** Qwen3-0.6B/1.7B/4B → 14B; Llama-3.2-3B → 3.1-8B; Llama-3.1-8B → 3.3-70B. All
  single-turn. In the reverse direction (14B → small) recompute does not help.

**Our reimplementation's layer overlap (0.46 against 0.87).** The source-layer count is not the
cause: both use K = 8. The remaining difference is calibration. `rare.calib: task` (the pending
`STUDY=fulltest`) fits RaReCache's **basis** per benchmark on train, as the paper does; the **map**
stays the one generic translator. So after that run one difference from the paper remains, and it
must be stated: their map is task-specific, ours is generic.

## 5. The translator's calibration: options, and a recommendation

Nothing in the translator is tuned by search. Its fixed settings are K = 8 source layers,
λ = 0.01 and a token stride of 4; the only choice is the calibration text (2M tokens of
chat-formatted UltraChat).

| Option | Effort | Tooling |
|---|---|---|
| Per-task calibration: the same closed-form fit on each benchmark's train conversations | low, no code change | `python -m kvroute.translate.fit --texts-jsonl <task text>` |
| Mixed calibration: UltraChat plus the benchmarks' train text | low | the same |
| Sweep K, λ and the stride | medium | the same; score each with `translate.diagnose` and `tests/test_ridge_sanity.py` |
| A non-linear correction, or distillation as KV-Lingo does | high, new training code | not in the repo |
| A faster map (fused per layer, fewer bytes moved) | medium | translation is 48–68 ms, now the largest part of TTFT |

**Recommendation: do not retune the translator for the headline results.**
- Every record so far, the all-of-dev run included, was made with the current map. A new one means
  rerunning all of it before 2026-12-10.
- A better map leaves less for any selector to repair, and would probably remove the template-token
  gain, one of the three parts of `split25`.
- One generic map for every task is the more realistic serving setting, and RaReCache lists
  task-matched calibration as its limitation. State ours as a design choice.

**Optional robustness check, if a GPU hour is spare:** fit a per-task map for ConvFinQA only, and
rerun translated, recency, `split25` and RaReCache on the 60-conversation dev subset. It answers
what a reviewer will ask: does `split25` still beat recency under a task-matched map, and does the
template-token gain disappear as RaReCache predicts? The fit's duration on an A40 is not measured;
it should be much shorter than the 2M-token fit (the paper uses 128k–350k tokens).

## 6. Positioning, and claims not to make

> Selective recomputation of a translated cross-model KV cache was introduced by RaReCache (Sarkar
> et al., 2026), which scores each history token by how far its mapped KV falls outside the
> calibration subspace; the score is a property of the token and its translation, and never relates
> the history to the request that follows. Within a single model, query-aware selection (ProphetKV,
> RelaxKV), selection by a smaller auxiliary model (CacheClip, SpecCache) and learned selectors
> (CacheWeave) are established. We study the setting these leave open: multi-turn conversations over
> a shared document in which the history is translated at a model switch and the current turn's
> question arrives afterwards. We (i) select what to recompute from that question, with rankers
> trained on existing human evidence annotations that also give an oracle ceiling; (ii) evaluate on
> CoQA, QuAC and ConvFinQA, where prior evaluations of selective recompute were single-turn;
> (iii) compare against recency-only recompute and a reimplementation of RaReCache on the same
> Llama 3.2-3B → 3.1-8B pair.

Do not claim:
1. The first selective recompute for translated caches (RaReCache).
2. The first query-aware or the first learned selector (ProphetKV, RelaxKV, CacheClip, CacheWeave,
   SpecCache).
3. The first use of the small model's signal to choose what the target recomputes (CacheClip,
   SpecCache; not on a translated cache).
4. The one-pass scattered rebuild as a contribution. It is an implementation detail needed for a
   fair TTFT.
5. "Which matters more than how many" as a new insight. Cite RaReCache §4.3 and Budgeted Cache
   Repair, and say we extend it from a learned score to human evidence.
6. "RaReCache is query-blind" without the qualifier in section 1.
7. The first multi-turn cache translation (KV-Lingo §4.7). Claim the first multi-turn evaluation of
   *selective recompute* on translated caches, as far as we found.
8. That we reproduce RaReCache's numbers. Say "reimplemented from the paper; no code released", and
   give the calibration difference and the layer overlap.
9. Any general statement that attention-based selection works or fails across models.
10. That special tokens must be recomputed, unless tied to a generically calibrated map.
11. That quality is independent of contiguity.

## 7. What was searched

**arXiv search:** (a) "selective recomputation" AND (cross-model OR "KV cache transfer" OR "KV cache
translation"), from 2026-06-01; (b) abs:"KV cache" AND query-aware AND recompute AND (model OR
heterogeneous), from 2026-09-01; (c) abs:"KV cache" AND (supporting facts OR rationale OR evidence
annotations OR gold evidence), from 2025; (d) KV cache AND recomput* AND (multi-turn OR
conversation) AND (model OR switch), from 2026-08; (e) KV cache AND (translat* OR cross-model OR
mapping) AND (recompute OR recomputation OR repair), from 2026-09-15; (f) KV AND (recompute OR
eviction) AND (CoQA OR QuAC OR ConvFinQA OR FinQA): 0 hits; (g) KV cache AND (cascade OR escalat*
OR model switch OR handoff) AND recompute, from 2026-08.

**Papers with Code:** "query-aware selective recomputation of a translated cross-model KV cache";
"which tokens to recompute after mapping a small model's KV cache into a larger model"; "learned
token selector for selective KV recomputation trained on annotations"; "question-aware partial
recompute translated KV cache model handoff multi-turn conversational QA".

**Citation graphs:** RaReCache (5 citers: Baton, 2611.14051, BridgeKV, 2611.12062, PLatour; none
does question-aware recompute) and KV-Lingo (4 citers, none relevant). Heo et al. (2608.03893):
rate-limited, not obtained.

**Web search (outside Papers with Code and arXiv):** RaReCache code; cross-model translation with
query-aware selective recompute; gold "supporting facts" as a recompute oracle; OpenReview;
SpecCache. SpecCache, ProofKV, A3 (2511.17560) and QCFuse (2606.05875) came from web results and
were not read in full. A GitHub search found no RaReCache repository. One third-party repository
(`amw720386/ultra-cross-model-kv`, not peer reviewed, a different model pair, not verified by us)
reports its own rank-disagreement reimplementation scoring worse than a plain recent tail at a
similar budget.

**Not accessed:** the SpecCache PDF; the full texts of CacheBlend, EPIC, TurboRAG, KVLink,
Block-Attention and APE (only passages of the first two); the Heo citation graph; OpenReview
submissions and workshop papers.

**Before submitting:** re-run arXiv searches (a), (b) and (e) with `date_from` 2026-12-01.
