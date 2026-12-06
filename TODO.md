# TODO: question-aware selective recompute for translated KV caches

Rewritten 2026-12-05, after every branch was merged into `main` and the router was set aside
(`archive/README.md`). The numbers behind each line are in RESULTS.md, whose index gives each
section's status; the code map is in CLAUDE.md; the report plan (due 2026-12-10) is
`PLAN_final_report.md`.

## Project focus

When a conversation switches from the 3B to the 8B, the 8B gets the 3B's KV cache through a ridge
translator, and the translation loses accuracy. Rebuilding a small part of the cache exactly (the
target recomputes those positions) repairs most of the loss. **Which part to rebuild** is the
question:
- RaReCache (Sarkar et al. 2026) picks the tokens the translation probably got wrong. Its score is a
  property of each token's translation and cannot relate the history to a question that arrives
  after the handoff (its single-turn prompts do include the question), and it was tested only on
  single-turn tasks.
- We pick the tokens **this turn's question needs**, in multi-turn conversations over a shared
  document. Human annotations (CoQA rationales, QuAC answer spans, ConvFinQA `gold_inds`) give both
  the ceiling and the training labels.

## Where it stands (2026-12-06)

**All of test (RESULTS.md "The dev winners on all of test (2026-12-06)"; every test conversation,
20%, selection timed inside TTFT) confirms dev**, every gain over recency within about a point of
its dev value:
- small and precise with the cross-encoder beats recency on all three (+1.9 / +1.5 / +2.1);
  `split25` on ConvFinQA and QuAC (+3.3, +1.7; CoQA +0.3 [0.0, 0.6], at the edge); small and precise
  with the trees on CoQA and QuAC (ConvFinQA +1.5 [−0.1, 3.1]).
- **RaReCache, calibrated per benchmark as the paper, loses to recency** on ConvFinQA (−4.1) and
  CoQA (−1.1), ties it on QuAC, and every one of our selectors beats it by 1.4–7.4 points. With the
  timing fix it costs 0.78–0.86× cold, the same as `split25`, so the gap is accuracy, not time.
- The winner depends on the benchmark: `split25` on ConvFinQA (at cold), small and precise with the
  cross-encoder on QuAC (0.5 from cold) and on CoQA (0.2 from cold, but at 27% rebuilt).
- The annotated evidence is still the ceiling, 1.2 / 2.9 points above the best selector on CoQA /
  QuAC.

From all of dev (RESULTS.md "Every selector on all of dev (2026-12-04)"; 3B → 8B, 20% of the
history, selection timed inside TTFT, one A40 type):
- **Recency is beaten.** Every selector that reads the document (the trees, `split25`, the
  cross-encoder, the 3B's attention, both "small and precise") gains significantly over recency on
  CoQA and QuAC, by 0.6–2.2 points. The 30–60-conversation runs could not see gains this size.
- **On ConvFinQA only the selectors that keep the template's special tokens and the recent tail
  beat recency:** `split25` (+2.7), small and precise (+1.5 trees, +2.2 cross-encoder).
- **`split25` is the best value:** at cold on ConvFinQA, within 1.4 / 0.8 points of cold on CoQA /
  QuAC, no neural model, 0.77–0.84× cold's TTFT.
- **Small and precise is the most accurate on CoQA,** but rebuilds 27% of a CoQA history there, so
  it is not an equal-budget comparison on CoQA.
- **The neural selectors cost too much time live:** cross-encoder 0.88–0.95× cold, the 3B's
  attention 0.97–1.15×, for gains the trees-based selectors match.
- **The annotated evidence is still the ceiling,** 1.7–4.0 points above the cross-encoder at a tenth
  of the budget.

Test split (2026-12-03, before all of dev picked a winner; RESULTS.md "Every deployable selector on
the test split"): RaReCache is the weakest selector at 20%; the trees at 5% match RaReCache at 20%
on accuracy, and the 3B's attention at 5% beats it on QuAC (+3.4 [0.5, 6.5]); against recency only
the trees and the attention on CoQA differ significantly (~+4 at 20%). Those runs do not include
small and precise or the cross-encoder, and have `split25` only at 20%.

## Still to do (report due 2026-12-10)

- [ ] **Decide the paper's claim** (team). `PLAN_final_report.md` frames the contribution as the
      router (choosing the model and how the history reaches it). With the router set aside, the
      claim becomes question-aware selective recompute alone; the plan's router steps (5, 7, 9) and
      its budget-unit question drop out. Agree on this before writing.
- [x] **The dev winners on all of test** (Audrey, 2026-12-06; `RUNBOOK_fulltest.md`, 8 A40s, ~16 h,
      ~$78 of Runpod credit): every test conversation, 9 conditions, RaReCache calibrated per
      benchmark. Report `results/fulltest_2026-12-06.*`; RESULTS.md section written; records on
      Audrey's laptop (`~/fulltest_results/`). Pods and volume deleted.
- [ ] **The budget sweep on dev** (`STUDY=sweep{02,05,10,20}`, `RUNBOOK_sweep.md`; set up, not run):
      every selector, the cross-encoder included, timed inside TTFT. Read with
      `python -m kvroute.labels.budget`. Feeds the headline figure (accuracy vs TTFT across budgets)
      (RaReCache's selection time is already remeasured by `fulltest`.)
- [x] **RaReCache's TTFT with selection:** remeasured on all of test (2026-12-06): 0.78 / 0.86 /
      0.79× cold, selection 6.5–8.2 ms per turn. Quote these; the test20 values (1.14–1.21×) are
      superseded.
- [ ] **Check the RaReCache reimplementation:** its layer overlap reads 0.46 where the paper gives
      0.87. Until explained, call it "RaReCache as we read the paper". (2026-12-06, `fulltest`: the
      per-benchmark basis raises it to 0.57 / 0.49 / 0.49, and each layer vs the shared set reads
      0.72 / 0.64 / 0.66 against the paper's 0.86–0.97: better, still short.) (2026-12-06: the source-layer
      count is not the cause, both use K = 8; calibration is the remaining suspect. `fulltest`
      calibrates the basis per task but keeps the one generic map, where the paper's map is also
      per task: state that difference. `docs/novelty_check_2026-12-06.md` section 4.)
- [ ] **Optional, a spare GPU hour: a task-matched translator for ConvFinQA** on the 60-conversation
      dev subset (translated, recency, `split25`, RaReCache). RaReCache reports that template tokens
      gain nothing under task-matched calibration, the opposite of our +6.1; this shows whether
      `split25` still beats recency there. Not for the headline numbers: do not retune the
      translator before the deadline (`docs/novelty_check_2026-12-06.md` section 5).
- [x] **RESULTS.md section for test05/test20** (2026-12-05: "Every deployable selector on the test
      split, at 5% and 20% (2026-12-03)").
- [x] **Re-check novelty for the claim without the router** (Wency, 2026-12-06:
      `docs/novelty_check_2026-12-06.md`; RaReCache and "Contiguity, Not Importance" read in full,
      the rest in part). The combination is still open as far as found: question-aware selection on
      a translated cross-model cache, trained on human evidence, evaluated multi-turn. Corrections
      for the paper and slides:
      - the **one-pass scattered rebuild is not a contribution** (RaReCache Fig. 5 / App. B.4,
        CacheBlend, EPIC): an implementation detail needed for a fair TTFT;
      - **"which tokens, not how many" is RaReCache's §4.3 heading**: cite it, and say we extend it
        to human evidence;
      - no "first" for cross-model selective recompute, query-aware or learned selectors, or a small
        model choosing what the large one recomputes (ProphetKV, RelaxKV, CacheClip, SpecCache,
        CacheWeave);
      - RaReCache uses **our 3B → 8B pair** and reports **no recency baseline**;
      - three results elsewhere cut against ours (template tokens, gold evidence as the repair unit,
        contiguity): section 3 of the note says how to answer each.
- [ ] **Re-run the novelty searches just before submitting** (arXiv queries (a), (b), (e) in the
      note's section 7, `date_from` 2026-12-01): five related papers appeared in the last five weeks.
- [ ] **Revise the paper outline.** PLAN's (Days 4–6) has routing sections and calls the
      question-aware selectors a negative result; all of dev reversed that (`split25` and small and
      precise beat recency on all three benchmarks).
- [ ] **The final analysis and the paper draft** (last section).
- [ ] **Small fixes found during `fulltest`:** `labels/rebuild.py`'s footnote still calls
      recompute TTFT "an upper bound (one forward pass per rebuilt span)", stale since
      `rebuild.single_pass`; `stage_models.sh` line 58 passes `--exclude "onnx/*" "openvino/*"`, so the
      second pattern is read as a file name and the bge-small / ms-marco downloads fail (harmless
      for the selector runs, which load the fitted models from the archive).
- [ ] **Final pass** (PLAN Day 7): figures, proofreading, and reproducibility (every reported number
      traceable to a committed result file and the command in RESULTS.md's *Reproduce* table).

Not planned before the deadline (future work unless someone has a spare GPU night): predictors #6,
#7 and #11 below; #4 (the 3B's attention) as a feature of the trees on the GPU.

## Done

Each line is a RESULTS.md section; the numbers are there.
- 2026-11-30 (Ben): how much and which part of a translated cache to rebuild (`hybrid_N`,
  `recompute_S`; F5).
- 2026-12-01 (Audrey): the annotated evidence vs decoy vs recency; the pointer check; BM25 offline
  and on the GPU; the trees ranker (#1); RaReCache reimplemented; every selector at 20% on 30–60
  conversations.
- 2026-12-02: one-pass rebuild and its timing (Audrey); predictors #2 and #3 offline (Wency); #4
  and #5 offline and the 3B's attention as a GPU selector (Katherine); the split budget (#8) and the
  per-turn selector router (#9: captures nothing, so use a fixed selector) (Ben).
- 2026-12-03 (Audrey): the test split at 5% and 20%; RaReCache's selection time fixed; the budget
  sweep set up.
- 2026-12-04 (Katherine): `recompute_xenc` (#3 live) and small and precise (#10); every selector on
  all of dev, 8 pods, selection timed inside TTFT.
- 2026-12-05: every branch merged into `main`; the router and the preliminary work archived.
- 2026-12-06 (Audrey): the dev winners on all of test, 8 pods; RaReCache calibrated per benchmark
  and timed with the fix. (Wency: the novelty re-check.)

## Predictors of what to rebuild

Each ranks the document's units for a turn; scored offline on coverage of the annotated evidence
(all of dev), then on the GPU as a `recompute_<name>` condition.

| # | Predictor | Status |
|---|---|---|
| 1 | Gradient-boosted trees over hand-built features (`predict/evidence_model.py`) | **done**; on all of dev as `recompute_predicted` |
| 2 | Trees + dense-retriever and zero-shot cross-encoder scores | done offline; not on the GPU (#3 superseded it) |
| 3 | Fine-tuned cross-encoder inside the trees (`predict/xenc_ranker.py`) | **done**; on all of dev as `recompute_xenc`: accurate, but 0.88–0.95× cold's TTFT |
| 4 | The 3B's attention, document tokens only (`predict/attn_ranker.py`) | **done**; on all of dev as `recompute_attn`: accurate, but 0.97–1.15× cold's TTFT. Not tried as a feature of the trees on the GPU |
| 5 | Probe on the 3B's hidden states | done offline; weaker than #4 everywhere |
| 6 | Trained on outcomes (which unit's rebuild lowers KL / gold NLL) | not tried |
| 7 | Relevance × RaReCache's translation-error score | not tried |
| 8 | Split budget: special tokens, then recency, then the ranker (`recompute_split<P>`) | **done**; `split25` is the best value on all of dev |
| 9 | Per-turn router among selectors (`predict/selector_router.py`) | done; captures nothing |
| 10 | Small and precise: special tokens + last 64 tokens + the ranker's top 2 units | **done**; on all of dev as `recompute_precise{trees,xenc}` |
| 11 | Rebuild only when the ranker is confident | not tried |

Notes: QuAC's evidence is its answer span, so read QuAC results as an upper bound. The rankers were
trained with the gold previous answer; live they read the 3B's own.

## Final analysis: what the paper reports

For each benchmark, with every selector at the same budget (and a sweep over budgets):
1. **Against RaReCache:** our best selector vs theirs, paired by turn: score drop, KL, ΔNLL of the
   gold answer, with conversation-bootstrap intervals (`labels/rebuild.py --compare`).
2. **Accuracy against a cold rebuild:** loss vs cold in points, and the share of the
   nohist → cold gap closed. Cold is the ceiling, translated the cheap end.
3. **Time against a cold rebuild:** time to first token as a ratio of cold's, and in ms. Measured on
   a dedicated GPU, the median of 5 repeats after 2 warmups, including the selector's own time.
4. **The headline figure:** accuracy vs time to first token, one curve per selector across budgets,
   with cold, translated and the annotated evidence (ceiling) as reference points.
5. Per-benchmark, never pooled: the three annotate different things.
6. State the assumptions: the shared prefix is resident on the target, RaReCache is reimplemented,
   QuAC's evidence is the answer, the timings come from one GPU type (A40), the 3B/8B pair is
   matched-KV, and dev chose the selectors that test reports. The 3B and 8B score nearly the same,
   so loss against cold cannot show whether the 8B's extra ability survives translation (KL and gold
   ΔNLL against cold are unaffected): state it as a limitation.
