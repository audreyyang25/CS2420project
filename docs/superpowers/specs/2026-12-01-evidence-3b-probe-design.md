# Design: ranking a turn's evidence by reading the 3B (TODO #4 and #5)

Written 2026-12-01 (Katherine). Branch `evidence-3b-probe`, cut from `evidence-recompute` at
`9c5a24d`. Builds on Audrey's evidence study and learned ranker (RESULTS.md, 2026-11-30 and
2026-12-01; TODO.md predictors #4 and #5).

## Goal

When a conversation switches 3B → 8B by translation, recomputing the document units this turn's
question needs beats recomputing recent tokens, but only when those units are known: the annotated
evidence beats recency by 6–13 points (CoQA/QuAC), while BM25 does not beat it at all. Audrey's
boosted trees find 0.81 / 0.55 / 0.33 of the evidence offline (ConvFinQA / CoQA / QuAC, coverage at
1× the evidence's size).

This asks whether **the source model's own reading of the question** finds more. At switch time
the 3B holds an exact cache of the history, so prefilling just this turn's question on it gives two
signals for every unit of the document, from inputs available before the answer:

- the attention from the question's tokens to the unit's tokens, per layer and head;
- the question's and the unit's hidden states.

## Success criterion (the gate)

Offline, on the whole **dev** split, in the format of `predict/evidence_model.py eval`: coverage at
1× and 4× the evidence's size, and top-1, with conversation-bootstrap intervals.

**Go to the GPU** (a `recompute_<name>` condition at the same budget as the others) when
"trees + 3B scores" beats Audrey's trees alone on coverage at 1× with a 95% interval above zero on
**CoQA or ConvFinQA**. QuAC is reported but cannot decide it: its evidence is the answer span, so it
is an upper bound. Any ranker that beats the trees on its own is also reported.

## Non-goals

- No GPU run, and no `recompute_*` condition in `labels/run.py`: that follows the gate.
- No timing. The selector's serving cost (one 3B prefill of the question's tokens on top of the
  3B's exact cache) is described here and measured on the GPU later; MPS timings mean nothing for
  an H200 or A40.
- No change to Audrey's modules. New code imports them.
- No model-generated history. Like Audrey's offline numbers, the history holds the **gold**
  answers, an optimistic proxy for the 3B's own (see Risks).

## Design

### 1. Extraction: one 3B pass per conversation (`kvroute/predict/evidence_3b.py`, needs torch)

- **Model:** `meta-llama/Llama-3.2-3B-Instruct` (the primary pair's source), bf16, on MPS when
  available, with `attn_implementation="eager"` so attention weights exist.
- **Input:** the whole conversation rendered with `translate.pair.chat_token_ids`, the same
  template the labelling runs use: the system message (shared instruction + document), then user
  question 0, gold answer 0, …, user question T−1. The final gold answer is left out because no
  question follows it.
- **Why one pass covers every turn:** the model is causal, so question t's tokens see the document
  and turns < t but never their own answer or anything later. Every turn's signals come from the
  one forward pass, and none can read the answer being predicted.
- **Alignment.** Unit `[c0, c1)` character spans come from `predict.evidence.units(conv)`. They
  become token positions the way `LabelRunner.system_char_pos` does it: the longest common token
  prefix of the full rendering and the system message cut at that character. So a BPE merge across
  a boundary moves the boundary by one token instead of misaligning it. Question t's positions are
  the tokens of its user-message **content**, found the same way by rendering the conversation up
  to and then including that message, with template special tokens excluded. A test decodes every
  span back to its text.
- **Document tokens only.** Attention columns are restricted to unit tokens: the shared
  instruction, template tokens and dialogue are never scored. This leaves out the attention sinks
  that RaReCache gives as the reason attention fails across models.
- **What is stored, per conversation** (one `.npz` per conversation, so the run resumes by skipping
  files that exist):
  - `attn[t, u, layer, head]`, float16: question t's attention mass on unit u, i.e. the attention
    summed over the unit's tokens and averaged over the question's tokens. 28 × 24 = 672 values per
    (turn, unit).
  - `h_unit[u, layer, :]` and `h_q[t, layer, :]`, float16: mean-pooled hidden states at layers
    {14, 21} (of 28). Units come before every question, so `h_unit` is per conversation.
  - `unit_tokens[u]`, plus metadata: `conv_id`, benchmark, split, token count, git sha.
- **Memory.** Full attention for every layer would not fit beside the model in 16 GB. A forward
  hook on each decoder layer therefore reduces that layer's weights to the question-row ×
  unit-column masses before the next layer runs, and returns only the reduced tensor.
- **Limits:** conversations longer than `max_tokens` (config, default 4096) are skipped and
  counted. The train split is subsampled (`train_limit` conversations per benchmark, default 400,
  seeded). Dev is used in full, to match Audrey's reported numbers.

### 2. Rankers (`kvroute/predict/evidence_3b_eval.py`; numpy + scikit-learn, no torch)

Each one scores every unit of a turn. `take()` then fills the character budget as in
`predict/evidence.py`.

| | score | training |
|---|---|---|
| **A_mass** | `attn` averaged over layers and heads | none (zero-shot) |
| **A_density** | A_mass ÷ unit tokens | none |
| **B** | logistic regression over log(`attn` + ε), all 672 values, standardised | train annotations |
| **C** | logistic regression over `PCA(h_q) ⊙ PCA(h_unit)` (128 dimensions per layer, PCA fitted on train) and their raw cosine, at layers 14 and 21 | train annotations |
| **trees + 3B** | Audrey's `HistGradientBoostingClassifier` on her `FEATURES` + A_density, B and C | train annotations |

- **Labels** are hers: a unit is positive when it overlaps the turn's annotated evidence
  (`dataset()` in `evidence_model.py`). One model per benchmark.
- **Regularisation** for B and C is chosen by 5-fold cross-validation on train, grouped by
  conversation.
- **No leakage through stacking.** The B and C scores fed to the trees on **train** are
  out-of-fold predictions (the same grouped folds), so the trees never see a score fitted on their
  own row's label. On dev they are the full-train models' scores.
- **The baseline trees** are refit here on the same train subsample, so "trees + 3B" vs "trees"
  differs only in the added features. The full-train trees' number from RESULTS.md is quoted
  beside them.

### 3. Evaluation and report

- `evaluate`/`summarise` mirror `evidence_model.py`: per benchmark, top-1 and coverage at ×1 and
  ×4 for A_mass, A_density, B, C, trees, trees + 3B and BM25, with each one's gain over the trees,
  paired by turn, with `labels.rebuild.conv_bootstrap_ci` intervals.
- Output: `archive/preliminary/results/evidence_3b_dev.{json,txt}`, with a `RunMeta` in the JSON.
- The report also lists the 10 highest-weighted (layer, head) pairs of B for each benchmark. Those
  are the heads that find evidence, and they say something about RaReCache's claim.

### 4. Configuration and commands

`configs/evidence_3b_probe.yaml` (`defaults: base`): model, layers, `max_tokens`, `train_limit`,
benchmarks, and the output directory `kvroute/data/evidence_3b/`.

```sh
python -m kvroute.predict.evidence_3b extract --config evidence_3b_probe --split train   # MPS, resumable
python -m kvroute.predict.evidence_3b extract --config evidence_3b_probe --split dev
python -m kvroute.predict.evidence_3b_eval --config evidence_3b_probe --out archive/preliminary/results/evidence_3b_dev
```

## Testing (CPU, tiny random Llama; `tests/test_evidence_3b.py`)

- **Alignment:** every unit's and question's token span decodes back to its text, including a
  boundary inside a BPE merge.
- **No future leakage:** changing turn t's gold answer, or any later turn, leaves every stored
  value for turns ≤ t unchanged. Changing the annotation leaves every feature unchanged.
- **The hook's reduction** equals the masses computed from full `output_attentions`, on a short
  input.
- **Resume:** a second run skips existing files and changes nothing.
- **Stacking:** the train-side B/C inputs to the trees are out-of-fold (checked by fold membership).
- The eval module imports without torch.

## Risks and open questions

- **Gold vs. model history.** At serving time the history holds the 3B's own answers. Offline it
  holds gold, as in Audrey's numbers, so the two compare fairly, but both are optimistic. The GPU
  test settles it.
- **QuAC** is an upper bound for every ranker.
- **Disk.** About 4.5 GB of features (≈0.8 MB per conversation, ~5,600 conversations), plus
  6.4 GB for the 3B and ~1 GB for a venv; the Mac has about 24 GB free. Clear the old transfer
  archives first.
- **Environment.** The Mac's miniconda has transformers 4.41, which cannot load Llama 3.1/3.2's
  RoPE scaling. The run uses a separate venv pinned to `pod-constraints.txt` (transformers 5.22.2).
- **Runtime on MPS is unmeasured.** About 3,500 dev and 1,200 train conversations. A 20-conversation
  timing on each benchmark comes first; if the projection exceeds about 4 hours, lower
  `train_limit` or subsample dev, and say so in the report.
- **Hugging Face access:** the account must have accepted the Llama license, and the Mac must be
  logged in.
- **ConvFinQA data** must be staged locally (the `stage_models.sh` block, pinned and hash-checked).
