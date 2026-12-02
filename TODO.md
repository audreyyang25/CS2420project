# TODO: question-aware selective recompute for translated KV caches

Written 2026-12-01 (Audrey). Branch `evidence-recompute`. The results behind each line are in
RESULTS.md (sections dated 2026-11-30 and 2026-12-01); the code map is in CLAUDE.md.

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

## Done so far (Audrey, 2026-12-01; 3B → 8B, dev split, dedicated A40)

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
  - On the GPU as `recompute_predicted`: running now.
- **RaReCache reimplemented** (`translate/rare.py`; no code released): their rank-disagreement
  score, checked against the paper's definition by `tests/test_rare.py`.
- **Running (pod `kvroute-rare20`):** `STUDY=rare20`. Every selector rebuilds 20% of the history:
  RaReCache, the boosted trees, BM25, recency (`tail`), plus the annotated evidence, dialogue,
  cold, translated and nohist, on the same 120 dev conversations. Copy results to
  `kvroute/data/rare20_runpod_2026-12-01/`.

## Next: other predictors of what to rebuild

Every predictor ranks the document's units (or tokens) for a turn and is scored the same two ways:
1. **Offline first:** coverage of the annotated evidence on all of dev
   (`python -m kvroute.predict.evidence_model eval`). This needs no GPU, so use it as the gate.
2. **Then on the GPU:** as a `recompute_<name>` condition at the same budget as the others.

| # | Predictor | Trained on | Why try it | Cost at serving |
|---|---|---|---|---|
| 1 | **Gradient-boosted trees over hand-built features** | annotations | **done** | <1 ms, CPU |
| 2 | Trees + a dense-retriever score (bge / e5) and a cross-encoder score as extra features | annotations | adds paraphrase matching, which BM25 cannot do; the trees learn when to trust it | one embedding per turn; a cross-encoder is ~10s of ms |
| 3 | A fine-tuned cross-encoder reading (question + recent dialogue, unit) | annotations | reads the words instead of scores of them | ~10s of ms per turn on GPU |
| 4 | The 3B's own attention from the question to the document (ProphetKV-style), document tokens only | nothing (zero-shot) | ProphetKV (ICML 2026) works within one model at 20%; RaReCache says attention fails across models because of sink/template tokens. Restricting to document tokens tests that | one 3B pass over the question; the 3B cache is exact |
| 5 | A linear probe on the 3B's hidden states for each unit | annotations | the source model already "knows" what the question needs; cheap to read off its own cache | negligible |
| 6 | Trained on **outcomes** instead of annotations: which unit's rebuild lowers KL / gold NLL most | GPU labels (per-unit ablation on a train subset) | targets accuracy directly, not human judgement; costs GPU time to label | as for the model chosen |
| 7 | Relevance × translation error: our ranker's score times RaReCache's score | annotations + calibration | rebuild what is both needed **and** badly translated | both |
| 8 | Split the budget: some recent tokens (the last answer, the template's special tokens) + some predicted units | none / tuned on train | recency won at 64 tokens on ConvFinQA partly because it covers special tokens, which the translator handles worst | as #1. **Built (Ben, 2026-12-01), not yet run on a GPU:** `recompute_split<P>` (special tokens first, then P% of the budget on recency, then the ranker); `STUDY=split20` runs split0/25/50 against `tail` and `predicted` at 20% |
| 9 | A per-turn router choosing among selectors | dev records, cross-validated by conversation (train would score the ranker in-sample) | the headroom check shows 3–4 points if it can be predicted | <1 ms. **Built (Ben, 2026-12-01):** `python -m kvroute.predict.selector_router`, CPU, from records. A pilot on the 2026-11-30 records (unequal budgets) captured little; the real test is on the rare20 / split20 records |

Notes:
- The trees never read the words; #2, #3 and #5 do.
- #6 needs labels from the GPU: start with a small train subset.
- QuAC's evidence is its answer span, so read QuAC results for #1–#5 as an upper bound.

## Before the final analysis

- [ ] **Rebuild scattered positions in one forward pass.** Every scattered span is currently its own
      pass (`recompute_S` in `labels/run.py`), so the time to first token of every selector except
      recency is an upper bound, 0.8–1.6× cold. Pass all selected positions together, with their
      own position ids, on top of the translated cache, as `hybrid_N` does for one span. Without
      this the time comparison is unfair to every selector, ours included.
- [ ] Add the selector's own time to the time to first token: ranking, embedding, or the 3B
      attention pass. CPU text ranking is ~1 ms today and is left out.
- [ ] **Final numbers on the test split**, in one run, after the predictor and the budget are
      chosen on dev. Nothing so far has run on test.
- [ ] More conversations if the intervals stay wide: dev has 30–60 per benchmark.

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
