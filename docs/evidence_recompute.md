# Rebuilding the right part of a translated KV cache: the experiment end to end

*State as of 2026-12-02, branch `evidence-recompute`. Every number below comes from a committed
results file, which is named next to it. The code paths are relative to the repository root.*

## Contents

1. [The question](#1-the-question)
2. [Setup: models, benchmarks, splits](#2-setup-models-benchmarks-splits)
3. [How a turn is labelled](#3-how-a-turn-is-labelled)
4. [Ridge KV translation](#4-ridge-kv-translation)
5. [The resident instruction prefix](#5-the-resident-instruction-prefix)
6. [Conditions and the rebuild budget](#6-conditions-and-the-rebuild-budget)
7. [The selectors: which tokens to rebuild](#7-the-selectors-which-tokens-to-rebuild)
8. [The single-pass rebuild](#8-the-single-pass-rebuild)
9. [Measuring time](#9-measuring-time)
10. [Measuring quality](#10-measuring-quality)
11. [Statistics](#11-statistics)
12. [The offline coverage study](#12-the-offline-coverage-study)
13. [Results](#13-results)
14. [Caveats, in order of importance](#14-caveats-in-order-of-importance)
15. [How to reproduce](#15-how-to-reproduce)

---

## 1. The question

A router may switch a conversation from a small model (Llama 3.2 3B) to a larger one (Llama 3.1 8B)
in the middle of the conversation. The larger model then needs the history in its own KV cache.

- **Cold.** The 8B re-reads every token. This gives exact quality and costs the most.
- **Translated.** A linear map turns the 3B's cache into an 8B-shaped cache with no 8B forward
  pass over the history. This is fast, but some accuracy is lost.
- **In between.** Translate everything, then let the 8B recompute a small part of the history
  exactly. The question is **which part**.

The experiment compares ways of choosing that part:

- **Recency:** the last tokens.
- **Prior work's selector:** RaReCache, which reads only the translation.
- **Rankers that read this turn's question:** BM25, boosted trees, a cross-encoder, and the 3B's
  own attention.
- **The human-annotated evidence:** the passage text that supports this turn's answer. It is the
  ceiling a question-aware selector aims at.

---

## 2. Setup: models, benchmarks, splits

### Models

| slug | HF id | layers | KV heads × head dim | KV width per layer | RoPE scaling |
|---|---|---|---|---|---|
| `llama-3.2-3b` (source) | meta-llama/Llama-3.2-3B-Instruct | 28 | 8 × 128 | 1024 | llama3, factor 32 |
| `llama-3.1-8b` (target) | meta-llama/Llama-3.1-8B-Instruct | 32 | 8 × 128 | 1024 | llama3, factor 8 |

- **Shared properties:** both use the same tokenizer and the same chat template, and both have
  `rope_theta` = 5·10⁵.
- **Different RoPE scaling:** the scaling factor differs between the two. Section 4.2 explains
  why that does not matter.
- **Precision:** both run in bf16 on one A40.

### Benchmarks

All three are conversational QA over a shared document: every turn's question is about the same
passage or report.

| benchmark | document | answer form | score | evidence annotation |
|---|---|---|---|---|
| ConvFinQA | financial report: pre-text, a table, post-text | a number or yes/no | strict numeric match (`bench/convfinqa.py::answer_correct`) | `gold_inds`: the sentences and table rows the answer's program reads, per source question |
| CoQA | story or article | short free-form phrase, or `unknown` | SQuAD token F1 | the annotator's *rationale* span |
| QuAC | Wikipedia section | a verbatim passage span, or `CANNOTANSWER` | SQuAD token F1 | the gold answer span itself |

- **Where the annotation lives:** adapters store it as character spans of the system message, in
  `conv.meta["evidence"][t]`.
- **QuAC's evidence is its answer.** Finding it is most of the task, so read QuAC numbers as an
  upper bound throughout.

### Splits

Splits are by conversation, never by turn: 60/20/20, fixed and committed in `splits/`.

| | train | dev | test | mean turns / conversation |
|---|---|---|---|---|
| ConvFinQA | 2071 | 691 | 690 | ~3.65 |
| CoQA | 4248 | 1421 | 1411 | ~15.3 |
| QuAC | 6940 | 2314 | 2313 | ~7.2 |

Which split each part uses:

- **Fitting:** every ranker is fit on **train**.
- **Reported numbers:** everything below is on **dev**. Test has not been touched.
- **The GPU studies:** they use the first 60 / 30 / 30 dev conversations for accuracy, and
  20 / 10 / 10 for timing.
- **Scored turns:** turn 0 has no history to hand off, so only turns t ≥ 1 are scored. That gives
  163 / 387 / 196 scored turns.

---

## 3. How a turn is labelled

`kvroute/labels/run.py` (`LabelRunner`) does the following for each conversation.

1. **The history is the source model's.** The 3B answers every turn greedily, and its answers
   become the history (the `src` rollout). The cache a handoff carries is therefore the cache the
   3B actually built.
2. **Every condition answers the same turn.** At each turn t ≥ 1 the 8B answers turn t under every
   condition. All conditions see the identical history, the 3B's, and the identical prompt (the
   user's question t).
3. **The history is a chat-template rendering.** The template is Llama 3's:
   - `<|begin_of_text|>`;
   - the system header, followed by the system message (instruction, then the document);
   - then, for each earlier turn, a user header with the question and an assistant header with
     the 3B's answer;
   - each message closed by `<|eot_id|>`.

   The new turn's user message and the assistant header form the *prompt*, which every condition
   prefills.
4. **Decoding.** The 8B decodes greedily (`temperature: 0`) up to `max_new_tokens`: 128 tokens
   for ConvFinQA and 512 for CoQA/QuAC.
5. **Recording.** The output is scored, and quality and timing fields are written as one
   `TurnRecord` (`kvroute/schema.py`) per conversation × turn × condition.

Let H denote the number of history tokens and P the number of prompt tokens. For this study the
median H is 908 / 604 / 934 (ConvFinQA / CoQA / QuAC). These are short histories.

---

## 4. Ridge KV translation

Code: `kvroute/translate/ridge.py` (fit and apply) and `kvroute/translate/pair.py` (loading,
rendering, features). The ridge algebra and RoPE plumbing are vendored from Heo et al.'s
`kvtransfer` (`third_party_kvtransfer/`, commit 0d39a44). The checkpoint is
`kvroute/data/translators/primary_ridge_k8/`, fitted 2026-11-23 on an H200 at git e5d7428, with a
clean tree.

### 4.1 What is being predicted

In a transformer layer ℓ, every token position t stores a key and a value for each KV head:

$$K^{(\ell)}_t,\; V^{(\ell)}_t \in \mathbb{R}^{n_{kv}\times d_h} = \mathbb{R}^{8\times128}.$$

A translator is a function from the source's per-token KV, for all 28 of its layers, to the
target's per-token KV, for all 32 of its layers. It is applied **independently at every token**:
there is no attention and no mixing across positions.

This works because a token's KV in either model is a function of (approximately) the same thing:
the token in its context. A linear map between the two models' representations of that thing
captures much of the relationship.

### 4.2 Removing position: RoPE stripping

Llama applies rotary position embeddings (RoPE) to keys before caching them. For position t and
each pair of dimensions (i, i + d/2), with frequency θᵢ:

$$
\begin{pmatrix}\tilde k_i\\ \tilde k_{i+d/2}\end{pmatrix}
= m\begin{pmatrix}\cos t\theta_i & -\sin t\theta_i\\ \sin t\theta_i & \cos t\theta_i\end{pmatrix}
\begin{pmatrix}k_i\\ k_{i+d/2}\end{pmatrix},
$$

where m is the model's `attention_scaling`, which is 1.0 for both models here.

The cached key is therefore $\tilde k_t = m R_t k_t$, where k_t is the *content* key. The same
content at a different position is a different cached vector. That is a nuisance for a regression
that pools all positions together.

**Strip.** So the fit (and every application) first undoes the rotation, using the **source
model's own rotary module**:

$$k_t = R_t^{-1}\tilde k_t / m = (\tilde k_t\odot\cos - \mathrm{rotate\_half}(\tilde k_t)\odot\sin)/m^2,$$

with `rotate_half(x) = [−x_{d/2:}, x_{:d/2}]`. Here cos and sin already include m (see
`third_party_kvtransfer/.../rope.py`).

**Predict, then re-rotate.** The map predicts a content key for the target. That key is then
rotated with the **target model's own rotary module** at the same position.

**Why the scaling mismatch is harmless.** The two models use different llama3 RoPE scaling
factors (32 and 8), which give different θᵢ. Because each model's own module is used on its own
side, the mismatch is handled exactly.

Two related notes:

- **Values carry no RoPE** and are used as cached.
- **`compat_report` misses the mismatch.** It records `rope_mismatch: False` for this pair because
  it compares only theta and whether a scaling block is present, not the factor. The handling
  above does not depend on that flag.

All stripping and rotating happens in fp32.

### 4.3 Features and targets

Both models' KV is **flattened per layer**, head-major, into a 1024-vector. Column h·128 + j is
head h, dimension j.

- **Key features:** RoPE-stripped keys.
- **Value features:** values as cached.

For target layer ℓ_t and kind κ ∈ {K, V}:

- the **input** is the concatenation over k = 8 selected source layers (section 4.6):
  $x_t \in \mathbb{R}^{8\cdot1024} = \mathbb{R}^{8192}$;
- the **output** is that target layer's flattened (stripped) K or V:
  $y_t \in \mathbb{R}^{1024}$.

### 4.4 Calibration data

**Texts.** The texts come from UltraChat `train_sft`, staged by `translate/stage_calib.py` to
`kvroute/data/calib/ultrachat_train_sft_chat.jsonl`:

- 12,000 natural chats;
- then 4,000 long chats, built by concatenating conversations to ~48k characters and capped at
  64k.

**Chat formatting is essential.** Every chat is rendered with the target's chat template, so the
fit sees the special tokens that every labelling history contains.

- An earlier fit on chats joined as plain text gave special tokens ~100% relative KV error.
- Translated CoQA KL then came out ~1.0, worse than a text summary.
- `ModelPair.assert_same_tokens` re-tokenises every rendering with the source tokenizer and stops
  on the first mismatch.

**Sampling.**

- **Shuffle:** the texts are shuffled at seed 0 (`fit.py`) before the budget cut, so both blocks
  are represented.
- **Truncation:** each text is cut to 2,048 tokens (`--max-len`).
- **Stride:** positions are kept at stride 4 starting at 1 (`1::4`). Position 0, the BOS, is
  excluded: it is a constant, and section 4.7 handles it separately.
- **Budget:** collection stops once 2M kept positions have been gathered. The checkpoint
  holds 2,000,116 positions from 5,788 texts.

**Forward passes.** Both models run the same token ids, one text at a time, in bf16. Each layer's
KV is read from the returned cache.

### 4.5 Sufficient statistics (streamed moments)

Holding 2M × (28 + 32) × 1024 features is impossible. The fit therefore accumulates moments
instead (`MomentAccumulator`), with one accumulator per kind:

- n;
- Σx̃ and Σỹ (fp64);
- the Gram matrix $G = \sum \tilde x\tilde x^\top$ (28,672 × 28,672, fp32, 3.06 GiB);
- the cross-moment $C = \sum \tilde x\tilde y^\top$ (28,672 × 32,768, fp32, 3.50 GiB);
- Σỹ² per column (fp64).

**Shifted moments.** Here x̃ = x − s_x and ỹ = y − s_y, where the shifts s are the means of the
*first* text. The shift is for numerical stability only: it keeps fp32 sums of squares from
cancelling. It is undone exactly at solve time.

**Selecting the rows and columns.** For a target layer, the 8192 input rows of G and C are chosen
by slicing: the 8 selected source layers' blocks of 1024. The target columns are that layer's
1024.

**Exact centring at solve time.** With $\bar d_x = \Sigma\tilde x/n$ and $\bar d_y = \Sigma\tilde y/n$:

$$
G_{xx} = G_{RR} - n\,\bar d_x\bar d_x^\top,\qquad
G_{xy} = C_{RC} - n\,\bar d_x\bar d_y^\top,\qquad
\mu_x = \bar d_x + s_x,\;\mu_y = \bar d_y + s_y .
$$

These are the centred Gram and cross-moments $X_c^\top X_c$ and $X_c^\top Y_c$, exactly as if the
data had been centred first.

### 4.6 Choosing the 8 source layers

Each target layer ℓ_t is regressed on k = 8 source layers. They are chosen by how well each source
layer *alone* predicts that target layer (`third_party_kvtransfer/.../select.py`):

1. **Probe each pair of layers.** For every source layer ℓ_s, target layer ℓ_t, head h and kind κ,
   fit **ordinary least squares** (λ = 0) from source head h's 128 features to target head h's
   128 columns. Because the pair is matched-KV, head h maps to head h.
2. **Score it by pooled R².** Pool the R² over the head's 128 columns:

   $$R^2 = 1 - \frac{\sum_c SS_{res,c}}{\sum_c SS_{tot,c}}.$$

3. **Average.** Average R² over the 8 heads, then over K and V:
   $\mathrm{score}(\ell_s,\ell_t) = \tfrac12(\bar R^2_K + \bar R^2_V)$.
4. **Pick.** For each ℓ_t independently, take the 8 highest-scoring ℓ_s, best first. There is no
   contiguity constraint.

Examples from the checkpoint:

- ℓ_t = 0 ← source layers [0, 1, 2, 3, 4, 5, 18, 6];
- ℓ_t = 31 ← [27, 26, 24, 25, 19, 18, 17, 21].

So early target layers draw on early source layers, and late on late, as expected. k = 8 was
chosen by KL to cold in our preliminary Experiment 3a.

The selection probe and the final map differ in one way. The probe is head-matched OLS, while the
final ridge (next section) regresses each target head on the **full** 8192-dimensional input.

### 4.7 The closed-form solve

For each target layer ℓ and kind κ separately, the solution is

$$
W^\star = (X_c^\top X_c + \lambda I)^{-1} X_c^\top Y_c = (G_{xx}+\lambda I)^{-1}G_{xy},
\qquad b = \mu_y - W^{\star\top}\mu_x,
$$

and the model is $\hat y = W^{\star\top}x + b$. Shapes: $W^\star \in \mathbb{R}^{8192\times1024}$ and
$b \in \mathbb{R}^{1024}$.

**Per head.** This is one multi-output solve per layer. In a multi-output ridge, each output
column is an independent ridge problem with the same left-hand matrix. So columns h·128 … h·128+127
of W* are *exactly* the per-head ridge solution for target head h, and one factorisation serves all
8 heads.

**Solver.**

- **Precision:** the solve runs in fp64.
- **Unique source sets:** a target layer whose selected source set is unique is solved with
  `torch.linalg.solve` (LU), falling back to `lstsq` on failure.
- **Shared source sets:** layers that share the same set share one LU factorisation.
- **Storage:** the weights are stored in fp32. In total that is 32 layers × 2 kinds × 8192 × 1024
  = 537M weights, or 2.0 GiB.

**λ = 0.01, unnormalised.** λ is added raw to the diagonal of a Gram matrix summed over ~2M tokens.
Relative to the per-token covariance $G_{xx}/n$ it is a ridge of ~5·10⁻⁹, so in practice the fit is
very close to ordinary least squares. It is well-posed only because 2M samples far exceed the 8192
features.

**Fit quality.** Per-head in-sample R² from the checkpoint:

| kind | mean | range |
|---|---|---|
| K | 0.876 | 0.717–0.987 |
| V | 0.751 | 0.449–0.945 |

Value R² falls from ~0.85 in early layers to ~0.66 in layers 26–30. Values are harder to predict
than (content) keys.

### 4.8 Applying the map at switch time

`RidgeTranslator.apply(src_cache, n_tokens=H)` works through these steps:

1. **Start the clock:** synchronise CUDA and start the timer.
2. **Prepare the source features.** For each source layer that some target layer uses:
   - strip the source RoPE from K, then flatten to [H, 1024];
   - flatten V;
   - cast to fp32.
3. **Predict each target layer.** For each target layer:
   - concatenate its 8 source layers in best-first order;
   - compute $\hat K_c = X_K W_K + b_K$ and $\hat V = X_V W_V + b_V$, which are [H, 1024] matrix
     multiplies;
   - reshape to [1, 8, H, 128].
4. **Re-rotate:** rotate $\hat K_c$ with the target's RoPE at positions 0 … H−1, then cast K and V
   to bf16.
5. **Fix position 0:** overwrite it with the target's own BOS KV, computed once by running the 8B on
   `<|begin_of_text|>` alone. Attention sinks make position 0 matter, and it is a constant, so it
   costs nothing.
6. **Stop the clock:** synchronise. `translate_ms` = elapsed time. Building the HF `DynamicCache`
   happens after the clock stops.

**Cost.** The cost is linear in H: about 32 × 2 GEMMs of [H × 8192] × [8192 × 1024], plus reading
2 GiB of fp32 weights. On the A40 it measured 48–68 ms at H ≈ 600–930 (section 13.3). That is now
the largest part of a handoff's time.

---

## 5. The resident instruction prefix

Each benchmark's system message begins with an instruction shared by every conversation (the
answer format). Before the document starts, a serving system would hold that shared prefix in the
target's own cache, as any prefix cache does.

So with `shared_prefix_resident: true`, positions [0, P_s) of every translated cache are
overwritten with the target's exact KV for that prefix (`splice_shared_prefix`):

- that KV is computed once per benchmark;
- the copy is timed separately and kept out of TTFT;
- this also covers position 0.

Only the conversation-specific part is translated: the document and the dialogue.

**Why this matters.** Without the splice, QuAC `translated` lost the output format: it wrote prose
instead of the literal `CANNOTANSWER`, and its F1 fell from 0.43 to 0.16.

**Floor for the selectors.** No selector may pick a position inside the resident prefix. Define
floor = P_s, or 1 if there is no shared prefix.

---

## 6. Conditions and the rebuild budget

| condition | what the 8B gets |
|---|---|
| `cold` | full prefill of history + prompt: the quality reference |
| `translated` | ridge translation of the history; prefill of the prompt only |
| `recompute_S` | translation, then recompute the positions of selection S exactly, then the prompt |
| `nohist` | system message + this question only: the quality floor |

### The budget

The selectors in the head-to-head study (`labels_rare20_*`) all rebuild the same number of
positions:

$$B = \lceil 0.2\cdot(H - \text{floor})\rceil$$

(`selector.fraction: 0.2`, `LabelRunner.selector_budget`). Because B excludes the resident
prefix, the share of the *whole* history rebuilt comes out at 17.9 / 17.6 / 18.3% (column `rebuilt`
in `archive/preliminary/results/rare20_2026-12-01.csv`).

`recompute_evidence` has no budget: it rebuilds exactly the annotated spans, which come to
5.2 / 2.0 / 2.4% of the history.

---

## 7. The selectors: which tokens to rebuild

Every selector returns a sorted set of history positions in [floor, H). These are merged into runs
(spans). Selection happens before the timed handoff, and section 9 explains how it is timed.

### 7.1 Recency: `recompute_tail`

This selector takes the last B positions, [max(floor, H − B), H). It is `hybrid_N` with N = B. It
reads nothing and costs nothing to choose.

What it covers in practice: the most recent dialogue turns. These contain the template tokens
that say whose turn it is, which the translator handles worst.

### 7.2 BM25: `recompute_retrieved`

Code: `kvroute/predict/evidence.py`.

**Units.** The document (the system message after the shared instruction) is split into units:

- each line;
- split further into sentences at `.`, `!` or `?` followed by whitespace;
- so a table row is one unit;
- headers ("Passage:", "Table:") and empty lines are dropped.

**Words.** Words are SQuAD-normalised: lower case, with punctuation and articles removed.

**Query.** The query is three things:

- this turn's question;
- the previous question;
- the previous assistant message *as the history holds it*. On the GPU that is the 3B's own
  answer.

This turn's answer is never used.

**Score.** Okapi BM25 over the units of one document, with k₁ = 1.5 and b = 0.75:

$$
\mathrm{BM25}(u,q) = \sum_{w\in q} \mathrm{idf}(w)\,
\frac{f(w,u)(k_1+1)}{f(w,u) + k_1\big(1-b+b\,|u|/\overline{|u|}\big)},
\qquad
\mathrm{idf}(w)=\ln\!\Big(1+\frac{N-n_w+0.5}{n_w+0.5}\Big),
$$

where:

- N is the number of units in this document;
- n_w is the number of units containing w;
- f(w, u) is the count of w in u.

IDF is per document, not over a corpus. The sum runs over query tokens, so a word repeated in the
query counts again.

**Mapping units to positions.** Units are ranked best first, with ties in document order. Each
unit's character span is mapped to token positions with `system_char_pos`, which takes the longest
common token prefix of the full rendering and a rendering cut at the character. Positions are taken
in rank order until B is filled, so **the last unit is cut** to fit.

Only document positions are eligible. The dialogue is never chosen by this selector.

### 7.3 Boosted trees: `recompute_predicted`

Code: `kvroute/predict/evidence_model.py`. This is a learned ranker over the same units. Its label
is "this unit overlaps the annotated evidence", and there is one model per benchmark.

**Features.** There are 30 features per unit at turn t, all known before the answer:

- **`bm25_{q,prevq,allq,preva,comb}_{rel,pct}`:** BM25 of the unit against five queries:
  - this question;
  - the previous question;
  - all questions so far;
  - the previous answer;
  - their union.

  Each appears both as a share of the best unit's score and as a rank percentile.
- **`anchor_a_*`:** position relative to the unit that best matches, or verbatim contains, the
  previous answer: same unit, next unit, 2–5 after, before, signed distance, found, verbatim.
  Conversations walk through the document in order. On QuAC "the sentence after the previous
  answer" alone beats BM25.
- **`anchor_q_*`:** the same, relative to the unit that best matches the previous question.
- **Position and shape:**
  - relative position in the document;
  - is-first;
  - log of the number of units;
  - log of the unit's length;
  - share of digits;
  - count of numbers shared with the questions (useful for ConvFinQA).
- **Question:**
  - number of content words;
  - the best unit's BM25 for the question (low for "what happened next?");
  - the turn index.

**Model.** scikit-learn `HistGradientBoostingClassifier` with:

- `max_iter=300`;
- `learning_rate=0.1`;
- `max_leaf_nodes=31`;
- `l2_regularization=1.0`;
- seeded;
- early stopping at sklearn's default (`'auto'`: on for more than 10k samples).

It is trained on all train conversations.

**Training uses the gold previous answer.** During training, the "previous answer" is the previous
turn's **gold** answer. On the GPU it is the 3B's own answer. This is a source of train/serve skew.

**Ranking.** Units are ranked by predicted probability, then taken exactly as BM25's are.

**Pickles do not travel.** scikit-learn pickles are not portable across versions, so the pod refits
the model before labelling. The refit is deterministic.

### 7.4 RaReCache: `recompute_rare`

Code: `kvroute/translate/rare.py`. This reimplements Sarkar et al. 2026 (arXiv 2610.11358),
Sec. 3.2, from the paper alone, because no code has been released. It uses the same ridge map and
the same 3B → 8B pair as ours. Its score reads **only the translation**, never the question.

**Calibration.** For each target layer ℓ and kind κ, run the map over the calibration texts and
collect its *content-space* predictions ŷ (keys before re-rotation). Then compute:

- their mean μ_{ℓκ};
- the top r = 128 eigenvectors $V_{\ell\kappa}\in\mathbb{R}^{1024\times128}$ of their covariance.

**The score.** For history token i:

$$
s_i = \sum_{\ell}\sum_{\kappa\in\{K,V\}} \big\| (\hat y_i-\mu) - (\hat y_i-\mu)V V^\top \big\|^2 ,
$$

which is the energy of the centred prediction *outside* the top-128 principal subspace. In the
paper's words, this is the distance between the full and the reduced-rank prediction (with the
bias refit). `tests/test_rare.py` checks that equivalence.

**The intuition.** Tokens whose translation is atypical for the map are where it is least
reliable.

**Selection.** Take the top-B positions in [floor, H) by s_i, scattered anywhere in the history,
document or dialogue.

**Choices the paper leaves open, made here:**

- keys are scored in content space;
- one basis, fitted on the map's own UltraChat calibration;
- the raw sum, with no per-layer normalisation.

**The fidelity check reads well below the paper.** `--check` reads a layer-8 vs layer-24 overlap of
top-30% sets of **0.46**, where the paper reports 0.87. So call it "RaReCache as we read the
paper".

### 7.5 Annotated evidence: `recompute_evidence` (the ceiling)

This rebuilds exactly the token positions of `conv.meta["evidence"][t]`. It is not deployable,
because annotations do not exist at serving time. It shows what a perfect question-aware selector
would buy.

Turns with no annotation are skipped. That leaves 378 of 387 CoQA turns and 162 of 196 QuAC turns.

### 7.6 Rankers scored offline only (not yet run on the GPU)

**Cross-encoder rankers (Wency).** Code: `kvroute/predict/evidence_neural.py` on
`origin/predictors-dense-xenc`; results in `archive/preliminary/results/evidence_neural_dev.*`.

- **Split of train.** Train is split in two by a hash of the `conv_id`. Part A fine-tunes a model,
  part B fits trees, so a learned feature is never scored on its own training data.
- **#2: trees plus zero-shot features.** The trees from 7.3, plus:
  - `dense_*`, the cosine between `BAAI/bge-small-en-v1.5` embeddings of unit and query;
  - `xzs_*`, a zero-shot `cross-encoder/ms-marco-MiniLM-L-6-v2` relevance score.
- **#3: a fine-tuned cross-encoder.** The same cross-encoder, fine-tuned per benchmark on part A,
  reading (previous question, previous answer, this question) against the unit.
  - Used alone, it ranks by its score.
  - "Inside the trees", its score is a feature (`xft_*`) of trees fitted on part B, together with
    the dense features.

  This last version is the "+ cross-encoder" ranker on the slides.

**3B-attention ranker (Katherine).** Code: `kvroute/predict/evidence_3b.py` and
`evidence_3b_eval.py` on `origin/evidence-3b-probe`; results in `archive/preliminary/results/evidence_3b_dev.*`.

- **Extraction pass.** One 3B forward pass per conversation over:
  - the system message;
  - every question, with the **gold** answers between them.

  Causality means question t sees the document and earlier turns, never its own answer.
- **`attn[t, u, layer, head]`:** question t's attention mass on unit u, *summed* over the unit's
  tokens and *averaged* over the question's tokens. It is taken for every layer and head:
  28 × 24 = 672 features.
- **`h_unit`, `h_q`:** mean hidden states of the unit and the question at a few layers.
- **Rankers built on these signals:**
  - **`a_mass`:** attention mass averaged over all heads.
  - **`a_density`:** that mass per unit token.
  - **`b`:** logistic regression over standardised log attention mass, one input per
    (layer, head), with C = 0.01.
  - **`c`:** logistic regression over products of PCA-reduced h_q and h_unit plus their cosine,
    per layer, with C = 0.01.
  - **`trees_3b`:** the 30 tree features plus `a_density` and out-of-fold `b` and `c` scores.
- **Training data:** trained on a 400-conversation sample of train per benchmark (1,071 / 5,673 /
  2,005 turns).
- **Heads with the largest positive coefficients** are in layers 12–15 (e.g. L12H16, L15H18,
  L12H3). These are mid-depth heads.

---

## 8. The single-pass rebuild

Given the selected positions $\mathcal S$ (|𝒮| = S), the 8B must:

1. replace the translated KV at those positions with its own;
2. then prefill the P prompt tokens.

The first implementation ran one forward pass per contiguous span. RaReCache's scattered picks are
hundreds of spans, so `recompute_rare` read **17–20× cold's TTFT**
(`archive/preliminary/results/rare20_2026-12-01.csv`, column `ttft_vs_cold`). Each 8B pass costs ~40 ms just to stream
its weights.

`LabelRunner.rebuild_one_pass` (`rebuild.single_pass: true`) does it in **one** pass:

1. **Inputs.**
   - The sequence is the selected tokens followed by the prompt.
   - Their position ids are their true positions, $q = (\mathcal S, H, \dots, H+P-1)$, so RoPE is
     applied correctly.
   - The past is the full translated cache of H positions.
2. **Mask.** Query j at position q_j may attend:
   - to *old* translated positions i < q_j, **except** the selected ones, whose translated KV is
     being replaced and must not be read;
   - to *new* positions (selected or prompt) k with q_k ≤ q_j, which are computed in this same
     pass.

   Formally, over the key axis [old H | new S + P]:

   $$
   \mathrm{allow}_{j,i}^{\text{old}} = [\,i<q_j\,]\wedge[\,i\notin\mathcal S\,],\qquad
   \mathrm{allow}_{j,k}^{\text{new}} = [\,q_k\le q_j\,],
   $$

   passed as an additive float mask (0 or the dtype's minimum). This works in SDPA and eager
   attention, but not in flash attention.

   Because the forward pass goes layer by layer, a later selected token sees the earlier ones'
   *rebuilt* KV at every layer. That is exactly what prefilling the spans one after another in
   order would give.
3. **Scatter.** HF appends the S + P new KV entries after position H.
   - Copy the first S into the selected slots.
   - Move the prompt's P entries up to [H, H+P).
   - Crop to H + P.

   The cache then has the same layout as the span-by-span version.

**Equivalence checks.**

- On CPU: `tests/test_labels.py` checks that both paths produce the same cache.
- On the A40: 95–98% of outputs are identical, and KL differences are at the bf16 floor.

**What this does to cost.** The rebuild's cost is now one forward pass over S + P tokens,
*whatever the positions are*. Every selector at the same budget takes the same time.

---

## 9. Measuring time

- **TTFT.** `ttft_ms` is the wall time from "the turn arrives" to "the first response token
  exists". It is the sum of:
  - `translate_ms`, the ridge apply (section 4.8);
  - `prefill_ms`, the 8B forward pass, plus the mask and the scatter.

  It excludes the resident-prefix splice (section 5) and the source rollout.
- **Repetition.** Each handoff runs 2 warm-up + 5 timed repeats, and each field is the **median of
  the 5**. Decoding, the KL pass and the gold NLL run once.
- **Shape effects.** The warm-ups also absorb a one-off per-shape cost (~35 ms on first use of a
  sequence length), which a server would not pay per request.
- **Selection is not timed.** `segment_spans` memoises the chosen spans per turn: the first
  warm-up computes them, and the timed repeats reuse them. That means the reported times exclude:
  - BM25 scoring;
  - the trees' feature building and prediction;
  - RaReCache's score (an extra pass of the map, `content_predictions`, plus 32 × 2 projections).

  Recency costs nothing to choose. The ~1–2 ms left in `ttft − translate − prefill` is the first
  decode step and overhead, not selection; earlier notes that read it as selection ("1–2 ms inside
  the clock") were corrected in TODO.md (since removed), RESULTS.md and CLAUDE.md on 2026-12-02. Selection cost
  still has to be measured on its own.
- **Timing set.** Timing comes from the one-pass study (`labels_rare20_onepass_*`): one dedicated
  A40, 20 / 10 / 10 dev conversations. `archive/preliminary/results/rare20_onepass_timing_2026-12-02.csv` holds per
  condition the medians over turns of `ttft_ms`, `translate_ms`, `prefill_ms`, `history_tokens` and
  `prefill_tokens`. It is built by `kvroute/figures/f6_headline.py --timing-records`.

### Why `translated` still costs ~40 ms of 8B time

Even with nothing recomputed, the 8B must run one forward pass over the prompt (16–19 tokens) to
produce the first token.

- At that size a forward pass is **memory-bound**: it streams all ~16 GB of bf16 weights once. At
  the A40's ~700 GB/s that is the ~40 ms floor in `prefill_ms` (37.6–39.7 ms).
- Adding 100–170 rebuilt tokens to the same pass adds only 8–22 ms.

---

## 10. Measuring quality

All quality fields come from `LabelRunner` and are summarised by `kvroute/labels/rebuild.py`.

- **Score.**
  - CoQA/QuAC: SQuAD token F1 against the human answer, with words normalised.
  - ConvFinQA: 1 if the reply's number equals the gold to the precision the reply states, else 0.
    A percentage and its fraction count as equal only when a percentage is in play. Yes/no
    answers are parsed.

  `acc` is the mean over turns.
- **Accuracy loss.** `drop` = acc(cold) − acc(condition), on the same turns. This is the headline
  quality number, given in points (×100). Negative means better than cold.
- **KL.** `kl_cold_vs_cond` is

  $$\frac1T\sum_{\tau<T}\mathrm{KL}\big(p_{\text{cold}}(\cdot\mid c_\tau)\,\|\,p_{\text{cond}}(\cdot\mid c_\tau)\big),$$

  with T = min(64, |cold reply|). Both distributions are teacher-forced on **cold's** reply, so
  every condition is judged on one token sequence.

  KL asks "does it think like cold?". The bf16 noise floor is ~1e-3.
- **ΔNLL of the gold.**
  - `nll_gold` is the mean per-token NLL of the benchmark's gold answer (≤128 tokens, end-of-turn
    included), teacher-forced from the same state.
  - `delta_nll_gold` is that minus cold's.
- **Share of the gap closed.**

  $$\text{closed} = \frac{\text{acc(cond)} - \text{acc(nohist)}}{\text{acc(cold)} - \text{acc(nohist)}},$$

  and likewise for NLL. This is reported in RESULTS.md.
- **Share of translation's loss recovered** (slides only):
  (drop(translated) − drop(cond)) / drop(translated).

---

## 11. Statistics

**Unit of resampling.** Turns within a conversation share a document and a history, so they are
not independent. Every interval is a **95% percentile conversation bootstrap**
(`rebuild.conv_bootstrap_ci`):

- 2,000 resamples at seed 0;
- each resample draws whole conversations with replacement;
- each resample takes the turn-weighted mean over their turns, matching how the point estimate is
  computed.

**Comparisons are paired.** A comparison between two selectors bootstraps the **paired per-turn
difference** (`rebuild.compare`). It is not a matter of reading whether two per-condition
intervals overlap.

**Why the GPU intervals are wide.** They rest on only 30–60 conversations, and scores are coarse:
ConvFinQA is 0/1, and on CoQA most turns tie at F1 1.0. Width scales as 1/√(conversations), so
halving it needs ~4× the conversations.

**The offline coverage study is much tighter.** It runs on the **full** dev split (691 / 1,421 /
2,314 conversations; 1,841 / 20,043 / 11,656 turns), so its intervals are ±0.01–0.03.

---

## 12. The offline coverage study

Code: `predict/evidence.py::evaluate`, `evidence_model eval`, `evidence_neural` and
`evidence_3b_eval`. All of them score the same way, with no GPU and no 8B.

For each dev turn with an annotation:

1. Rank the document's units.
2. Take units best first until their characters reach **the evidence's own size** (×1). A second
   setting uses ×4.
3. Compute:
   - **coverage** = |selected chars ∩ evidence chars| / |evidence chars|, which is recall at a
     budget equal to the evidence;
   - **top-1** = the best unit overlaps the evidence.

**How this differs from the GPU study.**

- The GPU study rebuilds 20% of the history, which is 4–10× the evidence's size.
- Offline, the "previous answer" in the query is the **gold** one. On the GPU it is the 3B's own
  answer.
- Kat's attention features come from a pass over the **gold** history.

Coverage is therefore a measure of *ranking quality*, not a prediction of GPU accuracy.

---

## 13. Results

### 13.1 Coverage of the annotated evidence (dev, offline)

Coverage at ×1 the evidence size. Sources: `archive/preliminary/results/evidence_neural_dev.txt` and
`archive/preliminary/results/evidence_3b_dev.txt`.

| ranker | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| BM25 (no training) | 0.43 | 0.40 | 0.18 |
| boosted trees (all of train) | 0.82 | 0.55 | 0.33 |
| fine-tuned cross-encoder, alone | 0.78 | 0.75 | 0.34 |
| trees + dense + fine-tuned cross-encoder | 0.84 | 0.76 | 0.42 |
| `b`: logistic regression on 3B attention | 0.81 | 0.86 | 0.50 |
| **trees + 3B attention (`trees_3b`)** | **0.85** | **0.86** | **0.51** |

Notes on the table:

- **`trees_3b` over the trees fitted on all of train** (paired, conversation bootstrap):
  - ConvFinQA +0.04 [+0.02, +0.05];
  - CoQA +0.31 [+0.30, +0.32];
  - QuAC +0.18 [+0.17, +0.19].
- **Attention alone is most of it on CoQA.** `a_density`, attention per token with no training at
  all, reaches 0.81 on CoQA.
- **QuAC is an upper bound**, because its evidence is the answer span.
- **The 3B-attention rows use a different trees baseline.** They were trained on a 400-conversation
  train sample; the other rows used all of train.

### 13.2 Accuracy at a 20% rebuild (GPU, dev)

Accuracy loss vs cold, in points, with 95% conversation-bootstrap intervals. 60 / 30 / 30
conversations. Source: `archive/preliminary/results/rare20_2026-12-01.csv`.

| condition | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| cold accuracy | 57.7 | 66.7 | 40.1 |
| `nohist` (floor) | 31.9 | 13.2 | 7.2 |
| `translated` | 12.3 [4.9, 19.4] | 5.6 [1.8, 9.5] | 5.6 [2.0, 8.8] |
| recency | 1.2 [−3.5, 6.0] | 3.8 [1.6, 6.5] | 2.7 [−0.6, 5.8] |
| BM25 | 6.7 [−0.6, 13.5] | 1.9 [−0.7, 4.6] | 1.7 [−1.2, 4.6] |
| boosted trees | 3.7 [−3.2, 9.9] | 0.9 [−2.1, 4.1] | 4.8 [1.5, 8.2] |
| RaReCache | 2.5 [−1.9, 6.8] | 1.4 [−1.5, 4.1] | 3.3 [−0.1, 6.6] |
| annotated evidence (2–5%) | 3.1 [−4.6, 10.1] | −1.4 [−4.7, 2.1] | −4.5 [−8.6, −0.1] |

KL to cold (lower is better):

| | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| translated | 0.446 | 0.251 | 0.144 |
| recency | **0.132** | **0.132** | **0.078** |
| BM25 | 0.434 | 0.171 | 0.120 |
| trees | 0.349 | 0.181 | 0.118 |
| RaReCache | 0.137 | 0.163 | 0.103 |
| evidence | 0.378 | 0.191 | 0.124 |

What these tables show:

- **No significant accuracy difference among selectors.** Recency, the trees and RaReCache are
  statistically tied: no paired difference among the four selectors is significant.
- **Recency has the lowest KL on all three**, significantly below the trees'. Recent tokens carry
  the template and the last answer, so they shape *how* the model answers.
- **The trees recover most of the loss on two benchmarks.** They recover 70% (ConvFinQA) and 84%
  (CoQA) of translation's loss, but only 14% on QuAC, where they find only a third of the
  evidence.
- **The evidence, at a quarter to a tenth of the budget, matches or beats cold.** On QuAC it beats
  cold significantly. So the remaining gap is *precision*, not budget.
- **The evidence fixes what is answered, not how.** Its KL is no better than BM25's: it changes
  *what* the model answers, not the style of the answer.

Results from earlier studies, for context (RESULTS.md):

- **Evidence vs controls.** At matched token counts, the evidence beats a random same-length
  "decoy" by 8–13 points on all three benchmarks. It beats recency by 6.4 (CoQA) and 12.6 (QuAC),
  and ties it on ConvFinQA.
- **BM25 at 64 tokens** did not beat `hybrid_64`.

### 13.3 Time to first token (GPU, dev, single-pass rebuild)

Medians over turns. One A40, 20 / 10 / 10 conversations. Source:
`archive/preliminary/results/rare20_onepass_timing_2026-12-02.csv`.

| | ConvFinQA | CoQA | QuAC |
|---|---|---|---|
| history tokens | 908 | 604 | 934 |
| cold | 173.4 ms | 119.2 ms | 185.4 ms |
| translated | 107.0 (65.3 translate + 39.7 8B) | 87.0 (47.7 + 37.6) | 108.7 (67.7 + 39.0) |
| any selector at 20% | 128.5–128.6 | 95.5–95.7 | 128.6–128.7 |
| annotated evidence | 114.2 | 91.0 | 116.4 |
| tokens the 8B prefills (20%) | 189 | 125 | 188 |

What these numbers show:

- **Rebuilding 20% is cheap.** It adds **21.6 / 8.5 / 19.9 ms** over `translated`.
- **Every selector costs the same, to 0.2 ms.** That is the effect of the single-pass rebuild.
- **Ratio to cold.** As the median per-turn ratio (`archive/preliminary/results/rare20_onepass_2026-12-02.csv`),
  translated reads 0.62 / 0.72 / 0.60 of cold's time, and any selector 0.74 / 0.81 / 0.74.
- **Translation dominates.** At 48–68 ms it is now the largest part, ahead of the 8B pass.
- **Selection is excluded** (section 9).

### 13.4 Figures

`kvroute/figures/f6_headline.py` reads the four results files above and writes
`archive/preliminary/results/headline_2026-12-02.{png,pdf,csv,json}`, with one PNG per panel:

- (a) accuracy loss;
- (b) timing breakdown;
- (c) loss vs TTFT/cold;
- (d) coverage.

---

## 14. Caveats, in order of importance

1. **Only the trees have been run on the GPU.** The cross-encoder and 3B-attention rankers have
   offline coverage only. Better coverage is not yet shown to give better accuracy.
2. **Selection time is not in TTFT.** Two costs in particular are unmeasured:
   - BM25 and the trees cost CPU time per turn;
   - RaReCache needs a second pass of the map.

   The 3B-attention ranker would also need a 3B prefill of the question, with attention outputs,
   at switch time.
3. **Offline and GPU studies use different budgets and inputs.**
   - Offline coverage uses the evidence's own size and the gold previous answer.
   - Kat's features come from a gold-history pass.
   - The GPU study uses 20% of the history and the 3B's own answers.
4. **The GPU studies are small**: 30–60 dev conversations, with wide intervals. Test is untouched.
5. **QuAC's evidence is the answer span**, so its numbers are an upper bound.
6. **RaReCache is our reading of the paper.** The layer-overlap check gives 0.46 against the
   paper's 0.87.
7. **The histories are short** (600–930 tokens). Cold grows with H, and so does translation (both
   linear), so how the savings scale needs longer conversations to check.
8. **The 3B and 8B score similarly on these benchmarks.** So "matches cold" says little about
   whether the 8B's extra capability survives the handoff. The 8B → 70B pair would test that.
9. **Configuration details:**
   - The translator's λ is effectively zero (section 4.7).
   - Five keys in `translate_fit_primary.yaml` are not read by any code: `fit.split`,
     `translator.center`, `strip_rope_k`, `exclude_bos` and `streaming_moments`. Their behaviour
     is hard-coded.
   - Kat's logistic regressions chose C = 0.01, at the edge of the search grid.

---

## 15. How to reproduce

```sh
# translator (H200 or a 48 GB card with --stats-device cpu)
python -m kvroute.translate.fit --config translate_fit_primary

# rankers (CPU)
python -m kvroute.predict.evidence --split dev                       # BM25 coverage
python -m kvroute.predict.evidence_model fit
python -m kvroute.predict.evidence_model eval --split dev --out archive/preliminary/results/evidence_model_dev

# GPU head-to-head at 20%, then the single-pass timing (A40, ~11 h and ~1 h)
STUDY=rare20 bash runpod_rebuild.sh
STUDY=rare20_onepass bash runpod_rebuild.sh

# summaries and figures (CPU)
python -m kvroute.labels.rebuild 'kvroute/data/rare20_runpod_2026-12-01/*.jsonl' --out archive/preliminary/results/rare20_2026-12-01
python -m kvroute.figures.f6_headline --timing-records kvroute/data/onepass_runpod_2026-12-02/*.jsonl
python -m kvroute.figures.f6_headline
```

The records themselves live outside git, on Audrey's laptop:

- `kvroute/data/rare20_runpod_2026-12-01/`;
- `kvroute/data/onepass_runpod_2026-12-02/`.
