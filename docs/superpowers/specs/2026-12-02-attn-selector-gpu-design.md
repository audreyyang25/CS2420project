# Design: the 3B-attention selector on the GPU (`recompute_attn`)

Written 2026-12-02 (Katherine). Branch `evidence-3b-probe`. Follows
`docs/superpowers/specs/2026-12-01-evidence-3b-probe-design.md`, whose offline gate passed
(RESULTS.md, "Rankers that read the 3B's attention: predictors #4 and #5, offline").

## Goal

Offline, the 3B's learned attention heads inside the trees find the annotated evidence far better
than the trees alone (coverage 0.852 / 0.857 / 0.511 against 0.816 / 0.548 / 0.333 on ConvFinQA /
CoQA / QuAC), and an ablation found the hidden states (#5) add nothing on top of attention. Coverage
is not accuracy. This test asks the real question: when the 8B rebuilds what the 3B probe picks and
keeps the rest translated, are its answers closer to `cold` than with recency, the trees,
RaReCache or BM25 at the same budget, and at what time to first token?

## Phase 1 (2026-12-02 overnight, for the class presentation)

A subset of this design, built and run first; Phase 2 is the rest, next week, on the same code.
- **Conditions:** `cold`, `translated`, `recompute_tail`, `recompute_predicted`, `recompute_attn`;
  `recompute_evidence` in the 5% study only. No `attnsplit`, RaReCache or BM25 in Phase 1.
- **Studies, in this order:** `attn05` (5%), then `attn20` (20%). Same 60 / 30 / 30 dev
  conversations as rare20.
- **Everything else as below:** the selection steps, the ranker fitted on the pod, selection time
  added to `ttft_ms`, the pinned date, the tests (minus those for `attnsplit`).
- **Pod:** one A40, Secure Cloud, created by `runpodctl` from the laptop only after the build passes
  its tests and review; deployed over SSH; results copied back to the laptop, then the pod deleted.
  A timer on the laptop stops the pod at 8 hours of pod time regardless.
- **Phase 2:** `attnsplit` (or Ben's `split<P>` with this ranker, to be decided with Ben), RaReCache,
  BM25, the 10% study, and folding the #5 ablation into `evidence_3b_eval`.

## What runs

**New conditions** (rebuild harness, `kvroute/labels/run.py`):
- `recompute_attn`: rebuild the document units ranked best by **trees + learned heads**, up to the
  selector budget.
- `recompute_attnsplit`: rebuild the last 64 history tokens, then the best-ranked units for the
  rest of the budget.

**Compared with** recency (`recompute_tail`), Audrey's trees (`recompute_predicted`), RaReCache
(`recompute_rare`) and BM25 (`recompute_retrieved`), all at the same budget; `cold` and
`translated` in every run; the annotated evidence (`recompute_evidence`, its own size) once.

**Three studies, one budget each** (the harness sets one `selector.fraction` per run): `attn05`,
`attn10`, `attn20` (5%, 10%, 20% of the history). Each has `labels_<study>_convfinqa.yaml` and
`labels_<study>_convqa.yaml`, as rare20 does: dev split, `src` rollout (the 3B's own answers),
one-pass rebuild (`rebuild.single_pass: true`), `timing: {warmup: 2, repeats: 5, report: median}`,
`shared_prefix_resident: true`. `recompute_evidence` is in `attn05` only.

**Conversations:** the first 60 ConvFinQA, 30 CoQA and 30 QuAC dev conversations (`--limit`), the
same as Audrey's rare20, so the 20% rows can be checked against her table.

**Not in this test:** Wency's predictor #3 (she runs it separately); the hidden-state probe (#5);
the test split.

## How `recompute_attn` selects

Per turn, inside `LabelRunner.segment_spans`, beside `rare` and `predicted`:
1. Copy the 3B's history cache (`src_cache`); HF caches grow in place.
2. Run the 3B (`pair.src`, loaded with sdpa as now) over this turn's prompt tokens on the copy. A
   forward pre-hook on each decoder layer's `self_attn` captures the queries of the question's
   content tokens after RoPE. Question positions are found as offline (`evidence_3b.token_spans`'s
   method): the user message's content only, template tokens excluded.
3. Recompute those rows' attention against the layer's keys (the cache after the pass), exactly as
   the model's eager attention does in transformers 5.22.2: the module's scaling, `repeat_kv` for
   grouped-query heads (24 query, 8 KV), causal mask, float32 softmax. Reduce to mass per document
   unit, per layer and head: summed over the unit's tokens (document tokens only, end-of-turn token
   excluded, as offline), averaged over the question's tokens. Shape `[units, 28, 24]`.
4. Score: the learned-heads logistic regression gives each unit a probability; it joins the trees'
   features (`evidence_model.turn_features`, computed with the 3B's own previous answer from the
   history, as `predicted` does); the trees give the final ranking.
5. Fill the budget best unit first, converting units to positions with `system_char_pos`, as
   `retrieved_spans` does. `attnsplit` takes the last 64 history tokens first (clamped to the
   budget and to positions after the resident prefix), then units, skipping positions already taken.

The masses are computed by a function that takes the model, the cache, the prompt ids, the question
positions and the unit positions, so the harness and the tests share one implementation.

## The ranker

`kvroute/predict/evidence_3b_ranker.py`: fit, save and load **trees + learned heads**.
- **Training data:** the offline features (`kvroute/data/evidence_3b/train/<bench>/`, the seeded
  400-conversation sample) and the train annotations, one model per benchmark.
- **Model:** the learned-heads logistic regression as in `evidence_3b_eval` (grouped 5-fold CV for
  C; standardised log masses), then the trees on the trees' features plus the learned-heads score,
  given out-of-fold on train.
- **Fitted on the pod** before labelling, after re-extracting the train features there (about
  4 minutes on an A40), because scikit-learn pickles are not portable across versions.
  `runpod_rebuild.sh` does both when the files are missing.
- Config key `attn_ranker: {path: kvroute/data/predict/attn_ranker.pkl}`. A missing file stops
  `labels.run` at startup with a message saying how to fit it.

## Timing

- **Selection is timed for every recompute condition in these studies:** CUDA-synchronised, once
  per turn, when `segment_spans` computes it (before the timed repeats). Recorded as
  `features.selector_ms` and **added to `ttft_ms`**, so every selector pays its own cost: about
  1–2 ms for the text rankers, the 3B's question prefill plus scoring for `attn`.
- Behind a config flag, `timing.include_selector: true`, set only in these studies; existing
  studies keep their behaviour.
- **The chat-template date is pinned** in these studies (`date_string: "26 Jul 2024"`, passed to
  every `chat_ids` rendering in the harness when the config sets it), matching the offline features.
  Unset elsewhere, so existing studies are unchanged.

## Failure handling

- A turn where a selector cannot select (no units, or nothing left after the prefix) raises
  `RuntimeError`, which `run_turn` logs as a skip, as for the other selectors.
- A missing ranker file stops the run at startup.

## Tests (CPU, tiny Llamas, in the existing suites)

1. **Equivalence:** the recomputed masses equal the reduction of the model's own eager
   `output_attentions` on the same input (tolerances as in `test_evidence_3b.py`).
2. **Train/serve consistency:** on one conversation rendered the same way, the harness path's masses
   equal `evidence_3b.extract_conversation`'s for the last question.
3. **Budget:** `attn` rebuilds exactly `selector_budget` positions, all inside the document;
   `attnsplit` contains the last 64 history tokens; `prefill_tokens == budget + len(prompt_ids)`.
4. **One-pass equivalence:** `recompute_attn` added to the one-pass vs span-by-span parametrisation.
5. **Timing:** with the flag on, `ttft_ms` includes `selector_ms`; with it off, records are
   unchanged.
6. **No leakage:** changing the labelled conversation's annotations or gold answers leaves the
   selection unchanged.
7. **Failure paths:** an empty selection is a logged skip; a missing ranker stops at startup.
8. **Ranker:** save/load round trip; the train-side learned-heads score is out-of-fold.

## The pod run and report

- `runpod_rebuild.sh` gains `STUDY=attn05|attn10|attn20` entries: preflight, the CPU suite,
  re-extract train features and fit the ranker (if missing), a 5-conversation smoke run, labelling,
  the per-study report. One command runs the three studies in sequence; everything resumes.
- **Prerequisites shared with rare20:** these studies also run `recompute_rare` and
  `recompute_predicted`, so the `attn*` entries must trigger the same steps the script runs for
  `rare20*` today: the RaReCache basis fit (with the UltraChat calibration file staged) and the
  `evidence_model` fit.
- **Comparisons per study** (`labels.rebuild --compare`): tail:attn, predicted:attn, rare:attn,
  retrieved:attn, attn:attnsplit, tail:attnsplit; in `attn05` also attn:evidence.
- **Combined table:** accuracy loss against `cold`, KL and TTFT ÷ cold per selector across the three
  budgets, per benchmark, never pooled.
- **Estimate:** roughly 9 hours on an A40, extrapolated from Audrey's one-pass run (1 hour for
  40 conversations × 7 conditions); about half on an H100. Measured from the first progress lines.
- Results come back by `runpodctl`; RESULTS.md gets a section in the format of the offline ones.

## Risks and open questions

- **Gold vs. model history:** the ranker was trained on gold-history features; here the 3B reads its
  own history. That is the realistic condition; a drop from the offline coverage is expected and
  will be reported, not corrected.
- **Coverage may not become accuracy,** as with the trees at 20%. The 5% budget is where the
  annotated evidence beat every selector, so a gain should show there first.
- **`runpod_rebuild.sh` is also edited on Ben's `split-router` branch** (pod layout); our change
  adds study entries only. Tell him before merging.
- **Wall-clock estimate is rough;** if the first progress lines project well past a day, reduce the
  conversation counts and say so.
