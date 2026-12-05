# TODO: question-aware selective recompute for translated KV caches

Written 2026-12-01 (Audrey), updated 2026-12-02 with the 20% head-to-head and the one-pass timing,
and (Ben) with the split budget (#8) and the per-turn selector router (#9).
Branch `evidence-recompute`. The results behind each line are in RESULTS.md (sections dated
2026-11-30 to 2026-12-02); the code map is in CLAUDE.md.

## Project focus

When a conversation switches from the 3B to the 8B, the 8B gets the 3B's KV cache through a ridge
translator, and the translation loses accuracy. Rebuilding a small part of the cache exactly (the
target recomputes those positions) repairs most of the loss. **Which part to rebuild** is the
question:
- RaReCache (Sarkar et al. 2026) picks the tokens the translation probably got wrong. It never reads
  the question, and it was tested only on single-turn tasks.
- We pick the tokens **this turn's question needs**, in multi-turn conversations over a shared
  document. Human annotations (CoQA rationales, QuAC answer spans, ConvFinQA `gold_inds`) give both
  the ceiling and the training labels.

The main thing left to test is **which predictor of "what to rebuild" works best**, and the final
analysis is that predictor against RaReCache, against recency, and against a cold rebuild, on
accuracy and on time to first token.

## Where it stands (2026-12-02)

At 20% of the history, **our ranker ties RaReCache, and no selector beats recency on accuracy**: all
land 1–5 points from cold, and no paired difference is significant. Of those four, recency stays
closest to cold's predictions (lowest KL); spending the budget on the template's special tokens first,
then recency, then the ranker (#8, `split25` / `split50`) is closer still, but no more accurate. A per-turn router
choosing among selectors (#9) captures nothing, so the paper uses a fixed selector. Rebuilt in one pass, every selector costs the same, 0.74–0.81× cold's time
to first token, so **the selectors now compete on accuracy alone**. The annotated evidence at 2–5% of
the history still beats every selector at 18% on CoQA/QuAC (by 3–9 points): the open problem is
finding the evidence **precisely**, not rebuilding more of it. Rebuilding more than the evidence
appears to hurt; a guess at why is that exactly rebuilt irrelevant text pulls the answer toward it,
as the pointer check showed exact text does. Not tested.

## Done so far (Audrey, 2026-12-01/02; 3B → 8B, dev split, dedicated A40)

- **Evidence study** (with Ben's rebuild study as the base): rebuilding the annotated evidence beats
  random spans of the same size by 8–13 points and recency by 6–13 (CoQA/QuAC); on QuAC it beats
  cold itself. Random exact spans recover nothing: the tokens matter, not just how many.
- **Pointer check** (CPU, from the records): exactness pulls the answer only toward the right span,
  so a wrong guess costs about what translating does.
- **BM25 retrieval**: offline it finds 0.43 / 0.40 / 0.18 of the evidence (ConvFinQA / CoQA / QuAC).
  On the GPU at 64 tokens it does **not** beat recency, and stays 4–8 points under the ceiling.
- **Router headroom** (`labels/headroom.py`): choosing recency or BM25 per turn gains nothing
  significant when chosen by KL, and 3–4 points (CoQA/QuAC) when chosen by gold NLL, an upper bound.
- **Learned ranker, predictor #1: gradient-boosted trees** (`predict/evidence_model.py`). It uses
  scikit-learn's `HistGradientBoostingClassifier`, one model per benchmark, trained on the train
  split's annotations.
  - Inputs: about 30 pre-answer features per document unit (a sentence or a table row): BM25 to
    each question and the previous answer, position relative to the previous answer, unit shape,
    question vagueness.
  - Offline it finds **0.81 / 0.55 / 0.33** of the evidence, against BM25's 0.43 / 0.40 / 0.18.
  - On the GPU at 20% (`recompute_predicted`): loss vs cold 3.7 / 0.9 / 4.8 points. Ties RaReCache
    (−1.2 / +0.5 / −1.5) and recency (−2.5 / +2.9 / −2.1), none significant; significantly worse
    KL than recency on all three, and significantly worse than BM25 on QuAC (−3.1).
- **Predictors #2 and #3, offline** (Wency, 2026-12-02; `predict/evidence_neural.py`, on a laptop).
  Coverage of the evidence on all of dev, ConvFinQA / CoQA / QuAC. The baseline is #1's trees fit
  on the same half of train, 0.78 / 0.54 / 0.32:
  - #2, trees + dense + zero-shot cross-encoder: 0.80 / 0.68 / 0.36.
  - #3, the fine-tuned cross-encoder alone: 0.78 / 0.75 / 0.34.
  - **#3 as a feature of the trees: 0.84 / 0.76 / 0.42**, the best ranker so far.
  - Not on the GPU yet: neither is a `recompute_*` condition, and the cross-encoder's time per
    turn is not measured.
    (2026-12-05 note: #3 inside the trees ran on the GPU on all of dev as `recompute_xenc`, timed
    inside TTFT: RESULTS.md "Every selector on all of dev (2026-12-04)".)
- **RaReCache reimplemented** (`translate/rare.py`; no code released): their rank-disagreement
  score, checked against the paper's definition by `tests/test_rare.py`.
- **20% head-to-head** (`STUDY=rare20`, 60 ConvFinQA + 30 CoQA + 30 QuAC): loss vs cold, points,
  ConvFinQA / CoQA / QuAC: recency 1.2 / 3.8 / 2.7, BM25 6.7 / 1.9 / 1.7, ranker 3.7 / 0.9 / 4.8,
  RaReCache 2.5 / 1.4 / 3.3, evidence (2–5%) 3.1 / −1.4 / −4.5. Adding every earlier turn to any
  selector brings it within ~2.6 points of cold. Per-turn choice among the four is worth at most
  +2.5 points (CoQA, by KL). Records in `kvroute/data/rare20_runpod_2026-12-01/`.
- **Single-pass rebuild** (`rebuild.single_pass`, `STUDY=rare20_onepass`): every selector at 20%
  reads 0.74 / 0.81 / 0.74× cold, identical to recency; these times exclude choosing the tokens (`segment_spans` memoises the spans in the first
  warm-up; the timed repeats reuse them), so selection is still to be timed (2026-12-05 note: it is
  timed since, with `timing.include_selector`: first in the test05/test20 runs (2026-12-03), then; RESULTS.md "Every selector on all of dev (2026-12-04)");
  translation, 48–68 ms, is now the bigger cost. Quality matches the span-by-span run. Records in
  `kvroute/data/onepass_runpod_2026-12-02/`.
- **RaReCache check:** our reimplementation's layer overlap reads 0.46 where the paper gives 0.87.

## Next: other predictors of what to rebuild

Every predictor ranks the document's units (or tokens) for a turn and is scored the same two ways:
1. **Offline first:** coverage of the annotated evidence on all of dev
   (`python -m kvroute.predict.evidence_model eval`). This needs no GPU, so use it as the gate.
2. **Then on the GPU:** as a `recompute_<name>` condition at the same budget as the others.

| # | Predictor | Trained on | Why try it | Cost at serving |
|---|---|---|---|---|
| 1 | **Gradient-boosted trees over hand-built features** | annotations | **done**: ties RaReCache and recency at 20% | <1 ms, CPU |
| 2 | Trees + a dense-retriever score (bge / e5) and a cross-encoder score as extra features | annotations | **done offline (see above); not on the GPU** (#3, its sibling, ran on the GPU on all of dev, 2026-12-04). adds paraphrase matching, which BM25 cannot do; the trees learn when to trust it | one embedding per turn; a cross-encoder is ~10s of ms |
| 3 | A fine-tuned cross-encoder reading (question + recent dialogue, unit) | annotations | **done offline (see above); on the GPU on all of dev as `recompute_xenc` (2026-12-04, RESULTS.md "Every selector on all of dev").** reads the words instead of scores of them | ~10s of ms per turn on GPU |
| 4 | The 3B's own attention from the question to the document (ProphetKV-style), document tokens only | nothing (zero-shot) | ProphetKV (ICML 2026) works within one model at 20%; RaReCache says attention fails across models because of sink/template tokens. Restricting to document tokens tests that | one 3B pass over the question; the 3B cache is exact |
| 5 | A linear probe on the 3B's hidden states for each unit | annotations | the source model already "knows" what the question needs; cheap to read off its own cache | negligible |
| 6 | Trained on **outcomes** instead of annotations: which unit's rebuild lowers KL / gold NLL most | GPU labels (per-unit ablation on a train subset) | targets accuracy directly, not human judgement; costs GPU time to label | as for the model chosen |
| 7 | Relevance × translation error: our ranker's score times RaReCache's score | annotations + calibration | rebuild what is both needed **and** badly translated | both |
| 8 | Split the budget: some recent tokens (the last answer, the template's special tokens) + some predicted units | none / tuned on train | recency won at 64 tokens on ConvFinQA partly because it covers special tokens, which the translator handles worst | as #1. **Done (Ben, 2026-12-02, `STUDY=split20`):** `recompute_split<P>` (special tokens first, then P% of the budget on recency, then the ranker). No split beats recency on accuracy; `split25` / `split50` have the lowest KL of any 20% selector (0.07 / 0.13 / 0.07), significantly below recency's on ConvFinQA only and below the ranker's on all three. About half of the ranker's KL gap to recency is the special tokens |
| 9 | A per-turn router choosing among selectors | dev records, cross-validated by conversation (train would score the ranker in-sample) | the headroom check shows 3–4 points if it can be predicted | <1 ms. **Done (Ben, 2026-12-02):** `python -m kvroute.predict.selector_router`, CPU, from records. On split20's five selectors it beats the best fixed selector on its own target in 1 of 18 runs and loses in 2 (score / KL / gold ΔNLL × ridge / trees × 3 benchmarks): it captures **nothing**. The oracle's accuracy headroom (+7 to +15 points) is mostly greedy-decoding flips no pre-answer input predicts. Not yet run on rare20's records (RaReCache, BM25), which are on Audrey's laptop |

**Priority after the 20% run (2026-12-02).** Coverage is not the bottleneck: at 18% the ranker
already holds much of the evidence and still loses to the evidence alone. So try **precision** first,
and keep the tail, which recency shows carries the template tokens and the last answer:
- **10. Small and precise:** rebuild only the ranker's top one or two units plus the recent tail
  (#8 with the budget split fixed by the ranker). The union `recompute_predicted_tail` exists, but its
  parts share one `selector` budget, so a per-part budget (top-k units for `predicted`) is a small code
  change. Offline the top unit
  is evidence 0.84 / 0.54 / 0.31 of the time. First thing to run.
  (2026-12-05 note: ran on all of dev as `recompute_precise{xenc,trees}`: RESULTS.md "Every selector on all of dev (2026-12-04)".)
- **11. Rebuild only when confident:** size the rebuild from the ranker's score (a confident top unit
  alone; a flat score falls back to recency). Also a per-turn quality signal for the router.
- Then #6 (outcomes, which would learn to avoid distractors) and #4 (the 3B's attention, as a feature
  of the trees). #2 and #3 mainly raise coverage, so they come later.

Notes:
- The trees never read the words; #2, #3 and #5 do.
- #6 needs labels from the GPU: start with a small train subset.
- QuAC's evidence is its answer span, so read QuAC results for #1–#5 as an upper bound.

## Before the final analysis

- [x] **Rebuild scattered positions in one forward pass** (2026-12-02, `rebuild.single_pass`). Use
      it for every new timing run.
- [ ] Time the selectors themselves. They are NOT in the time to first token: `segment_spans`
      memoises the spans per turn, the first warm-up repeat computes them and the timed repeats
      reuse them. The 1–2 ms left in `ttft − translate − prefill` is the first decode step and
      overhead, not selection. Measure BM25, the trees and RaReCache's score (a second pass of the
      map) per turn; a selector that needs a GPU pass (#3, #4: the cross-encoder, the 3B prefill)
      has to be timed on the GPU and reported beside the TTFT.
      (2026-12-05 note: `timing.include_selector` charges each selector's own compute once, as
      `features.selector_ms`, outside the memo; the test05/test20 runs (2026-12-03) and the full-dev run timed tail, the trees, split25, the
      3B's attention, the cross-encoder and small-and-precise this way: RESULTS.md "Every selector on all of dev (2026-12-04)".)
- [x] RaReCache's selection time no longer charges a second pass of the map (2026-12-03; RESULTS.md):
      the test20 RaReCache TTFTs with selection (1.14–1.21× cold) are overstated, remeasured by the sweep.
- [ ] Check the RaReCache reimplementation's layer overlap (0.46 vs the paper's 0.87) before calling
      it their method.
- [ ] **Final numbers on the test split**, in one run, after the predictor and the budget are
      chosen on dev. Nothing so far has run on test. **Set up 2026-12-02:** `STUDY=test05` and
      `STUDY=test20` (`labels_test{05,20}_*`, `RUNBOOK_test.md`): recency, the trees, RaReCache and the
      3B's attention at 5% and 20%, selection inside TTFT, plus the evidence at 5% and split25 at 20%.
      Dev did not pick a winner, so test reports them all. **Ran 2026-12-03** (`results/test{05,20}_2026-12-03.*`): the trees at 5% match RaReCache at 20%
      on accuracy (no paired difference significant) at 45–88 ms lower TTFT; the 3B's attention at 5%
      beats RaReCache at 20% on QuAC (+3.4 [0.5, 6.5]).
      (2026-12-05 note: on all of dev a winner is clearer: `split25` and small-and-precise beat
      recency on all three benchmarks; RESULTS.md "Every selector on all of dev (2026-12-04)".)
- [ ] **The budget sweep on dev** (set up 2026-12-03, `RUNBOOK_sweep.md`): every selector, Wency's
      cross-encoder (`recompute_xenc`, `predict/xenc_ranker.py`) included and timed inside TTFT, at
      2 / 5 / 10 / 20% (`STUDY=sweep{02,05,10,20}`). Read with `python -m kvroute.labels.budget`:
      the smallest budget at which each selector matches RaReCache at 20%. Not yet run.
- [ ] More conversations if the intervals stay wide: dev has 30–60 per benchmark.
      (2026-12-05 note: done for dev at 20%: all of dev, 10 conditions; RESULTS.md "Every selector on all of dev (2026-12-04)".)
- [ ] A pair with a real capability gap (8B → 70B, FP8). The 3B and 8B score nearly the same here, so
      loss against cold cannot show whether the 8B's extra ability survives translation; report the
      share of the small → large gap retained there. KL and gold ΔNLL against cold are unaffected.

## Final analysis: what the paper reports

For each benchmark, with every selector at the same budget (and a sweep over budgets: 5 / 10 / 20 / 30%):
1. **Against RaReCache:** our best predictor vs their selector, paired by turn: score drop, KL,
   ΔNLL of the gold answer, with conversation-bootstrap intervals (`labels/rebuild.py --compare`).
2. **Accuracy against a cold rebuild:** loss vs cold in points, and the share of the
   nohist → cold gap closed. Cold is the ceiling, translated the cheap end.
3. **Time against a cold rebuild:** time to first token as a ratio of cold's, and in ms. Measured on
   a dedicated GPU, the median of 5 repeats after 2 warmups, and including the selector's own time.
4. **The headline figure:** accuracy vs time to first token, one curve per selector across budgets,
   with cold, translated and the annotated evidence (ceiling) as reference points.
5. Per-benchmark, never pooled: the three annotate different things, and recency wins on ConvFinQA
   at 64 tokens while the evidence wins on CoQA/QuAC.
6. State the assumptions: the shared prefix is resident on the target, RaReCache is reimplemented,
   QuAC's evidence is the answer, the timings come from one GPU type (A40), and the 3B/8B pair is
   matched-KV.
