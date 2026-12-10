# CS2420 — quality-aware per-turn LLM routing with KV cache transfer

Shared context for Claude Code. Four-person team writing a paper. Read this before touching
anything under `kvroute/`.

## Repo layout since 2026-12-05

**2026-12-10: README.md (setup, splits, how to build each selector) and RUNBOOK.md (every pod run)
are the entry points; TODO.md and the per-study runbooks are gone (git history). The router's own
code (`kvroute/route/`, `figures/f4_frontier.py`, its tests, `configs/route_*.yaml`,
`third_party_mtrouter/`, `runpod_{all,queue,gap_probe}.sh`) moved to `archive/router/`; it runs from
the tag `archive/router-in-package`. Sections below that describe the router are historical.**

Every branch is merged into `main` and deleted (tips kept as tags `archive/<branch>`). The main
question, **which part of a translated cache to recompute**, keeps its latest runs at the top level
(`results/`, `plots/`); the router and the preliminary work moved to `archive/router/` and
`archive/preliminary/` (`archive/README.md`). Their code is still in `kvroute/` and still tested:
move outputs, never code, when setting more aside. `configs/README.md` says which line of work each
config belongs to. RESULTS.md opens with an index of every section's status. The status notes
below are dated and partly historical.

## Status (2026-11-23)

- **Project focus from 2026-12-01: which part of a translated cache to rebuild, chosen from the
  question.** The plan, the predictors to try and the final analysis (against RaReCache, and
  against a cold rebuild on accuracy and time to first token) were in TODO.md (removed 2026-12-10;
  see git history). README.md and RUNBOOK.md now say how to build and run everything. Read them before
  starting new work on this branch.

- **Running:** Katherine's Runpod H200 pass. Tonight: the 3B → 8B fit plus labels on 3 test
  conversations per benchmark, for the status slides. Next: 3B ↔ 8B on train, test and dev, then
  Part B; then the 8B ↔ 70B pairs. The commands are in *What to run next* below.
- **Built, waiting on those labels:**
  - Part B, the safety predictor (`predict/`);
  - the router and simulator (`route/`);
  - MTRouter's own estimator as a baseline (`route/mtrouter.py`, code vendored in
    `third_party_mtrouter/`): needs the `tgt` rollout of **both** directions, and a GPU pass to
    embed histories;
  - the live router (`route/live.py`): tested on tiny models only, **never run on a GPU**;
  - the F1 handoff figure and the F4 frontier figure (`figures/`);
  - the leak-free tail probe (`LabelRunner.tail_probe`, 2026-11-28): written into every new `src`
    record's `features`, never run on a GPU, so no record has it yet;
  - the capability-gap probe (`labels/gap_probe.py`): never run on a GPU.

  All of them are tested on synthetic records. The router needs **both directions** on train and test.
- **Open team decision:** frame F4 at a compute budget (μ > 0). Without a per-model cost,
  `always_large` is nearly unbeatable. See *Router and simulator*.
- **ConvFinQA, the harder 3B ↔ 8B benchmark (2026-11-29): two gap measurements that disagree.**
  Audrey's gold-history probe (`gap_probe_convfinqa`, dev, 100 conversations) read **+11.0**,
  but it was scored with the first scorer, which accepted any number within 1% of the gold and
  any ×100 / ÷100 reading; that tolerance credited arithmetic slips ("25487" for 25587). Ben's
  own-history test (8B's history, 60 train conversations, A40, strict scorer) read **+5.3**
  [−0.6, 11.2] number-only and **+4.6** [−1.8, 10.6] with worked answers; with the old tolerance
  the same test read +8.6. The scorer is now strict (`bench/convfinqa.py::answer_correct`), and
  the probe's stored replies can be rescored with no GPU (`gap_probe --rescore`). **That rescoring
  decides whether the full ConvFinQA labelling is worth running.** RESULTS.md has both.
- **Done 2026-11-30 (A40, dev, 3B → 8B; RESULTS.md, figure F5): how much of a translated cache to
  rebuild, and which part.** Recomputing the last 64–128 tokens costs ~3 ms over `translated` and
  recovers most of what translation loses (ConvFinQA: a 12.3-point loss falls to 0.6 at
  `hybrid_128`); per token, the dialogue is worth far more than the document, and the chat template's
  special tokens alone recover 6 points on ConvFinQA. So the cheap lossy handoff should be
  `hybrid_64`/`hybrid_128`, not `translated`. What was run: `hybrid_N` swept over N = 16 … 1024 (HOW MUCH), and the new `recompute_S` (WHICH PART:
  `system`, the document; `dialogue`, every earlier turn; ConvFinQA's `pretext` / `table` /
  `posttext`; and, scattered through the dialogue, `questions`, `answers` and `special`, the chat
  template's special tokens), each judged against `cold` on its own target, so no capability gap is
  needed. Compare parts per token rebuilt: every rebuilt span, and then the prompt, is its own
  forward pass (`hybrid_N` runs tail + prompt in one, and each pass of the 8B costs ~20 ms on an A40
  just to read the weights), so `recompute_S`'s TTFT is an upper bound. Even `recompute_dialogue`
  reads 0.82× cold where `hybrid_64`, nearly the same tokens, reads 0.61×. (Fixed 2026-12-02 by
  `rebuild.single_pass: true`: see the one-pass bullet below.)
  Configs `labels_recompute_{convfinqa,convqa}` (3B → 8B, src rollout, dev; outside the router's
  globs); `python -m kvroute.labels.rebuild` puts every handoff on quality (accuracy, KL, ΔNLL, the
  share of the nohist → cold gap closed) against cost (share of the history rebuilt, TTFT vs cold).
  Needs the 3B → 8B translator on the pod. **Unattended: `bash runpod_rebuild.sh`** on a 48 GB pod
  (steps in *Pods: code and venv on /root*; link `kvroute/data/recompute` and the translators into
  `/workspace`): a preflight (translator, data, every model file readable, runpodctl can see the
  pod), the CPU suite, a smoke run, both studies, the report, then the stop after `HOLD_MIN`, with
  `MAX_HOURS` (8) as a backstop. It took 1.5 h for ConvFinQA (60 conversations) and 4.7 h for
  CoQA/QuAC (30 each) on an A40. The records are on Ben's laptop
  (`kvroute/data/rebuild_runpod_2026-11-30/`); the report with intervals is `results/rebuild_2026-11-30.*`.
- **Done 2026-12-01 (A40, dev, 3B → 8B; RESULTS.md): does the part the human annotations point at
  beat recency?** `recompute_evidence` recomputes the document spans each benchmark annotates as
  supporting this turn's answer (CoQA's rationale, QuAC's gold span, ConvFinQA's `gold_inds`
  sentences and table rows, per source question via `qa_split`; adapters put them in
  `conv.meta["evidence"]`). `recompute_decoy` (same span lengths, random elsewhere in the document,
  seeded) and `recompute_recent` (same token count at the end) rebuild exactly as many tokens;
  `recompute_A_B` is the union of parts (`evidence_dialogue`). Results: the evidence beats decoy by
  8–13 points on all three and recent by 6.4 (CoQA) and 12.6 (QuAC); on ConvFinQA it ties recent
  (whose KL is lower), and evidence + dialogue matches cold at 12% rebuilt. **On QuAC the evidence
  beats cold itself** (−4.5 [−8.6, −0.1]). `labels/pointer.py` (CPU, from the records) shows a random
  exact span barely pulls the answer (decoy text +0.01 of its words) while the evidence pulls it hard
  (+0.09–0.11): exactness helps where the model already looks, so a predictor would earn the gain and
  a wrong guess costs about what translating does. Still an upper bound until a predictor finds the
  evidence from the question, the next step. Configs `labels_evidence_*`;
  `STUDY=evidence bash runpod_rebuild.sh` (~4.3 h on an A40); report `archive/preliminary/results/evidence_2026-12-01.*`;
  records on Audrey's laptop (`kvroute/data/evidence_runpod_2026-12-01/`).
- **Done 2026-12-01 (A40, dev, 3B → 8B; RESULTS.md): BM25 does not beat recency.** `recompute_retrieved`
  recomputes the 64 document tokens (`retrieval.tokens`) that BM25 (`predict/evidence.py`) ranks
  highest against this question, the previous one and the previous assistant message, the same budget
  as `hybrid_64`. Score differences vs `hybrid_64` are not significant (−4.9 / −0.7 / +1.6 points,
  ConvFinQA / CoQA / QuAC) and its KL is significantly worse on all three (on ConvFinQA it equals
  `translated`'s); the annotated evidence beats BM25 by 4–8 points. `labels/headroom.py`: an oracle
  choosing recency or BM25 per turn by KL gains nothing significant; by gold ΔNLL, 3–4 points on
  CoQA/QuAC, an upper bound. Configs `labels_retrieved_*`; `STUDY=retrieved bash runpod_rebuild.sh`
  (~3 h on an A40); reports `archive/preliminary/results/retrieved_2026-12-01.*`, `archive/preliminary/results/headroom_retrieved_*.txt`;
  records on Audrey's laptop (`kvroute/data/retrieved_runpod_2026-12-01/`).
- **Built 2026-12-01: a ranker trained on the annotations** (`predict/evidence_model.py`;
  RESULTS.md). Gradient boosting over the document's units from pre-answer features (BM25 to each
  question and the previous answer, position relative to the previous answer, unit shape), one model
  per benchmark, fit on train. On dev it covers 0.81 / 0.55 / 0.33 of the evidence (ConvFinQA / CoQA /
  QuAC) against BM25's 0.43 / 0.40 / 0.18. `recompute_predicted` puts it on the GPU (config
  `evidence_model.path`); `STUDY=rare20*` fits it on the pod first, because scikit-learn pickles do
  not travel between versions.
- **Built 2026-12-02, offline only: rankers that read the words** (`predict/evidence_neural.py`;
  RESULTS.md; predictors #2 and #3). #2 gives the trees a dense-retriever cosine and a
  zero-shot cross-encoder score per unit; #3 fine-tunes that cross-encoder on the train annotations
  and is ranked alone or as a feature of the trees. Train is cut in two by a hash of the conv_id:
  part A fine-tunes, part B fits the trees. On dev, #3 inside the trees covers 0.84 / 0.76 / 0.42 of
  the evidence against 0.78 / 0.54 / 0.32 for the trees on the same half. Not a `recompute_*`
  condition yet. Needs torch and transformers; it ran on a laptop (MPS) in about an hour.
- **RaReCache's selector, reimplemented** (`kvroute/translate/rare.py`): Sarkar et al. 2026 (arXiv
  2610.11358) Sec. 3.2 from the paper (no code released). A token's score is the part of its centred
  predicted K/V outside the top-128 principal directions of the map's calibration predictions, summed
  over layers and K/V. It reads only the translation, never the question or the target.
  `tests/test_rare.py` checks it against the paper's long-form reduced-rank definition.
  `recompute_rare` and `recompute_tail` (recency) share the selectors' budget (`selector.tokens` or
  `selector.fraction`) with `recompute_retrieved` and `recompute_predicted`. `STUDY=rare*` fits the
  basis first (stage with `STAGE_CALIB=1`); its `--check` read a layer-8-vs-24 overlap of **0.46
  where the paper gives 0.87**, so call it "RaReCache as we read the paper".
- **Done 2026-12-01 (A40, dev, 3B → 8B; RESULTS.md): every selector at 20% of the history.**
  Recency, BM25, the ranker and RaReCache each rebuild 20% (`labels_rare20_*`; `STUDY=rare20`,
  ~11 h for 60 ConvFinQA + 30 CoQA + 30 QuAC). Loss vs cold, points: recency 1.2 / 3.8 / 2.7, BM25
  6.7 / 1.9 / 1.7, ranker 3.7 / 0.9 / 4.8, RaReCache 2.5 / 1.4 / 3.3 (ConvFinQA / CoQA / QuAC).
  **The ranker ties RaReCache and no selector beats recency on accuracy** (no paired difference
  significant); recency has the lowest KL on all three, significantly below the ranker's. The
  annotated evidence at 2–5% still beats the ranker and RaReCache at 18% by 3–9 points on CoQA/QuAC,
  so precision, not budget, is the gap. Per-turn choice among the four (`labels/headroom.py`) is worth
  at most +2.5 (CoQA, by KL). Reports `archive/preliminary/results/rare20_2026-12-01.*`, `archive/preliminary/results/headroom_rare20_*.txt`;
  records on Audrey's laptop (`kvroute/data/rare20_runpod_2026-12-01/`).
- **Done 2026-12-02 (A40; RESULTS.md): the single-pass rebuild and its timing.**
  `rebuild.single_pass: true` (`LabelRunner.rebuild_one_pass`) rebuilds every selected position and
  the prompt in **one** forward pass under an additive mask, then scatters the new KV into place; the
  same cache as span by span (`tests/test_labels.py`), and on the GPU 95–98% identical outputs with
  KL differences at the bf16 floor. TTFT at 20%: **0.74 / 0.81 / 0.74× cold for every selector**
  (to 0.1 ms), translated 0.62 / 0.72 / 0.60; these times **exclude choosing the tokens** (`segment_spans` memoises the spans in the first
  warm-up; selection is still to be timed; 2026-12-05: it is timed now (since the test05/test20 runs of 2026-12-03), with `timing.include_selector`,
  which adds each selector's own compute once as `features.selector_ms` -- see RESULTS.md "Every
  selector on all of dev (2026-12-04)");
  translation (48–68 ms) is now the larger part. So the selectors differ only in accuracy. Configs
  `labels_rare20_onepass_*`; `STUDY=rare20_onepass` (~1 h); report `archive/preliminary/results/rare20_onepass_2026-12-02.*`;
  records on Audrey's laptop (`kvroute/data/onepass_runpod_2026-12-02/`). Any new scattered
  `recompute_S` timing should use `single_pass`.
- **Done 2026-12-02 (Ben; A40, dev, 3B → 8B; RESULTS.md): predictor #8 and #9, splitting the 20%
  budget and choosing a selector per turn.** `recompute_split<P>` spends the selector budget on every
  special token first, then P% of it on recency, then the evidence ranker's units
  (`LabelRunner.split_spans`; a segment name may now end in a number, `schema.CONDITION_RE`).
  `STUDY=split20` (~2.7 h on an A40, one pass, rare20's 120 conversations) ran split0/25/50 against
  `tail` and `predicted`. **No split beats recency on accuracy** (no paired difference significant);
  **split25 / split50 have the lowest KL of any 20% selector** (split25 0.069 / 0.125 / 0.071 against
  recency's 0.133 / 0.132 / 0.078; significant against recency on ConvFinQA only, against the ranker
  on all three).
  The run also checks the one-pass path: `tail`/`predicted` match rare20's span-by-span KL to three
  decimals on all 120 conversations, and `recompute_special` matches the 2026-11-30 run turn for turn
  (same tokens, 97–99% identical outputs; TTFT 450–1,124 ms → 93–123 ms). `python -m
  kvroute.predict.selector_router` (CPU, from records, cross-validated by conversation) learns which
  selector to use per turn; on split20's five it beats the best fixed selector on its own target in 1
  of 18 runs and loses in 2 (3 targets × ridge/trees × 3 benchmarks), i.e. **nothing**. Use a fixed
  selector. Reports `archive/preliminary/results/split20_2026-12-02.*`, `archive/preliminary/results/selector_router_split20_*`; records on
  Ben's laptop (`kvroute/data/split20_runpod_2026-12-02/`).
- **Done 2026-12-06 (Audrey; 8 A40s, test, 3B → 8B; RESULTS.md "The dev winners on all of test"):
  the test run of record.** Every test conversation (690 ConvFinQA, 1,411 CoQA, 2,313 QuAC;
  36,423 turns) under cold, translated, recency, `split25`, small and precise (trees and
  cross-encoder), the trees, RaReCache and the evidence ceiling, at 20%, one pass, selection inside
  TTFT. It ran once, at `fceedb9`. **Test confirms all of dev** (every gain over recency within about
  a point of dev's): small and precise with the cross-encoder beats recency on all three
  (+1.9 / +1.5 / +2.1), `split25` on ConvFinQA and QuAC. **RaReCache, now calibrated per benchmark
  on train as the paper does (`rare.calib: task`), loses to recency** on ConvFinQA (−4.1) and CoQA
  (−1.1). With the timing fix it costs 0.78–0.86× cold, so the gap is accuracy, not time. Its
  fidelity check rose to 0.57 / 0.49 / 0.49 (paper 0.87), so it stays "as we read the paper".
  Configs `labels_fulltest_*`; `RUNBOOK.md` (`STUDY=fulltest` on the `fulldev_*.sh` pod
  scripts, which take `SSH_KEY=`; `fulltest_check_shard.sh` checks a shard from the Mac). About 16 h
  and ~$78 of Runpod credit. Report `results/fulltest_2026-12-06.*`; records on Audrey's laptop
  (`~/fulltest_results/shard<k>/`). The pods and the volume are deleted.
- **Not started:**
  - the scienceworld / tau2 adapters;
  - the paper draft.

## Project

At each turn of a conversation a **router** chooses a **target model** and a **handoff**:

| Condition | What the target model gets |
|---|---|
| `warm` | **stay with the same model** (src → src): it already holds the whole history, so only this turn's prompt is prefilled |
| `cold` | it re-prefills the full history from tokens — **the quality reference**, maximum cost |
| `translated` | the source model's KV cache, mapped into the target's by a ridge translator (Heo et al. 2026) |
| `text` | a summary of the history, written by the source model, cold-prefilled |
| `hybrid_N` | translate the prefix, cold-prefill the last `N` tokens |
| `resume_N` | switch to a model that served an **earlier** turn: it still holds a valid cache prefix, so only the `N`-token gap since then is prefilled |
| `recompute_S` | translate the history, but let the target recompute one **part** of it, segment `S` (`system`, `dialogue`, an adapter-declared part such as ConvFinQA's `table`, or the scattered `questions` / `answers` / `special` tokens), in order, keeping the rest translated. `hybrid_N` asks how much to rebuild; this asks which part |
| `nohist` | **the quality floor**, not a handoff: the system message and this turn's user message only, no earlier turns. On CoQA/QuAC the passage is in the system message, so this is "passage + question" |

`nohist` (added 2026-11-27) brackets quality from below, as `cold` does from above, so a handoff is
reported as the **share of the `nohist` → `cold` gap it closes**, on F1, ΔNLL of the gold and KL.
It is in `schema.REFERENCE_CONDITIONS`: labelled on the `src` rollout (it ignores the history, so it
would be identical on `tgt`), never offered to the router (`route/table.py` skips it) and never fitted
by `predict/`. It is **not** zeroed KV: a zero key still takes softmax mass, so a zeroed cache
dilutes the real context instead of removing it. Records made before it have no `nohist` row; a
rerun on an existing file adds it, at the cost of re-rolling each turn and recomputing its `cold`.

The research question is **quality-aware** routing: predicting *per turn*, before committing,
whether a cheap handoff will hold quality. `cold` and `warm` bracket the problem — `cold` bounds
quality from above at maximum cost, `warm` bounds cost from below.

`resume_N` is **lossless**: a prefix cache is exactly correct in a causal model (a token's KV
depends only on tokens before it), so resuming gives cold's distribution at a fraction of the cost,
and `warm` is its `N = 0` case. It is therefore a **cost** condition, not a quality one — what the
router needs to know is whether that cache is still *resident*, which is a serving-system
assumption to state explicitly, not a model property. Measured on the `tgt` rollout by truncating
the target's own cache to `H − N`: the gap's *content* does not change the cost, so this gives the
exact cost without needing a genuinely interleaved trajectory.

**Routing is bidirectional.** The router must know when to switch *down*, not only when to
escalate. `MODEL_PAIRS` carries `primary_down` / `secondary_down`, and the ridge is directional, so
each needs its own fit (`translate_fit_primary_down.yaml`). A downgrade should actually fit more
easily — 32 layers × 1024 of source compresses into 16 × 512 of target, so there is more input
information than output dimensions. `MODEL_RANK` gives each slug a capability tier and
`TurnRecord.direction` reads `up` / `down` / `same` off it.

### Model pairs

Defined in `kvroute.schema.MODEL_PAIRS`.

Three models only: **3B, 8B, 70B**. `llama-3.2-1b` was dropped on 2026-11-11.

- **primary** — `llama-3.2-3b` → `llama-3.1-8b`. Cheap; used for all experiments.
- **secondary** — `llama-3.1-8b` → `llama-3.1-70b` (FP8). The headline latency story; fewer conversations.
- **primary_down** / **secondary_down** — the same pairs reversed. Each has its own translator fit
  (`translate_fit_*_down.yaml`) and labels config.

Every pair has a `translate_fit_<pair>` and a `labels_<pair>` config. All of them except
`labels_primary` are restricted to CoQA and QuAC until the other adapters land
(`tests/test_configs.py` enforces both).

**Every shipped pair is matched-KV** — 8 KV heads × `head_dim` 128 on all three models. That is
the regime Heo et al. validate, and the primary pair is now *exactly* the pair Exp 3a measured, so
**Exp 3a's numbers apply directly**, including the 15%-of-cold sanity threshold. That is the whole
reason the 1B went: at `head_dim` 64 it was the only mismatched model we shipped, and keeping it
would have meant re-establishing those thresholds before any of them could be trusted.

Mismatched geometry is still supported and still tested, because the fit never depended on
matching: each target head is regressed on the **full** source width, which is well defined either
way, so one code path fits every pair (`tests/test_ridge.py` builds a mismatched pair from tiny
models). `compat_report().matched_kv` is checked at run time and warns — and from a *named* pair
that warning now means the registry and the checkpoint have drifted apart, not a known limitation.
Full note in `translate/pair.py::MATCHED_KV_NOTE`.

**The 70B is `llama-3.1-70b` = `RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8` — FP8, and that must be
flagged wherever its numbers appear.** Decided 2026-11-20: the secondary pair used to target Llama 3
70B (`llama-3-70b`), which crosses the Llama 3 / 3.1 tokenizer and RoPE-scaling boundary and whose
bf16 checkpoint (~140 GB) was never staged and does not fit beside the 8B on one H200. That slug
and `secondary_fallback` are gone; every pair is now Llama 3.1/3.2 with one tokenizer. The checks
stay anyway: RoPE is handled *exactly* (keys un-rotated with the source's own rotary module,
re-rotated with the target's), and `ModelPair.assert_same_tokens` re-tokenizes every calibration
text with both tokenizers and raises on the first disagreement.

Running the 70B: FP8 needs Hopper or Ada (sm_89+), and transformers needs the `compressed-tensors`
package to load it (`setup_cluster.sh` installs it). Labelling holds both models (~70 + ~16 GB), so
it needs an **H200**; an 80 GB H100 does not hold the pair. Pass `--translator-offload`. The fits are
`sharded`; run `--estimate-only` on the card first. **None of this has run yet** — the first job
on a new machine should be a `--dry-run` of `labels_secondary`.

### Benchmarks

Fixed 2026-11-11. One adapter each in `kvroute/bench/`, chosen for two comparability axes plus an
agentic anchor:

| benchmark | why | structure |
|---|---|---|
| `scienceworld` | direct comparison with **MTRouter** (arXiv 2604.23530) | text sim, 1 command/turn, ≤50 steps, terminal score −100…100, 13 in-dist + 12 OOD task types, split 60/20/20 by variation |
| `coqa`, `quac` | direct comparison with **KV-Lingo** (arXiv 2609.32610 §4.7) | conversational QA over a **shared passage**: every turn is history-dependent while difficulty varies turn to turn. Programmatic F1 |
| `tau2` | agentic anchor | user turns must be **frozen** from a recorded run — see below |

**Status (2026-11-14):** `coqa` and `quac` are implemented (`bench/convqa.py`) and split
(`splits/`); `scienceworld` and `tau2` still raise `NotImplementedError`. Because `base.yaml`
lists all four, `labels_primary` cannot run on real data yet — use `labels_primary_convqa`, which
is identical but restricted to CoQA and QuAC. Both read the dataset's own `train` portion as
parquet from `kvroute/data/bench/`; reference answers are human-written, scored by SQuAD-style
token F1 — which scores *words*, so each benchmark's system prompt asks for answers in its
references' own form: CoQA short free-form phrases, or the literal `unknown`; QuAC a **verbatim
passage span** (often a sentence), or the literal `CANNOTANSWER` (~a fifth of turns). A single
shared "shortest phrase" prompt scored QuAC cold at **F1 0.03** on the first real run
(2026-11-14) against CoQA's 0.66 — the model answered sensibly but in the wrong form. A second
QuAC quirk then showed: its passages all **end with the literal `CANNOTANSWER`** (an artifact of
its span-extraction format), which a model told to copy from the passage treats as an
always-available answer — cold abstained on 8 of 12 turns where the gold had 3, inflating F1 to
~0.45 by "always abstain" and flattening every handoff's KL and ΔNLL, since a model that ignores
the history loses nothing when the history is degraded. The adapter strips that trailing token;
compare the model's abstention rate with the gold's on any rerun. Check
per-benchmark cold F1 before trusting any `score_drop`: a benchmark whose cold F1 is near 0 ties
every condition at a drop of 0 and carries no signal. CoQA has no id column, so its `conv_id` is a hash of the whole conversation
(story + every question + every answer) — see `splits/README.md` for why the first version
collided.

`mrcr` and `bfcl_v4_mt` stay registerable as probes but are out of the headline suite. MRCR has
one real task per conversation (the rest is haystack), so it carries no per-turn routing signal;
it is useful only as a translation-fidelity probe, and KV-Lingo already reports that long-context
retrieval (RULER) is where translation breaks.

**User turns must be static.** Every condition at turn *t* must see an identical history, or
`kl_cold_vs_cond` compares two different conversations. A live user simulator (τ²) makes `cold`
and `translated` diverge from turn 1, so τ² runs in **replay mode**: record the simulator once
against a reference agent, freeze the user turns, and say so in the paper.

**What must vary is handoff sensitivity, not task type.** If a turn does not depend on its
history, every handoff is free and the router trivially learns "always cheapest"; if every turn is
hard and history-dependent, it learns "always cold". Both are null results. CoQA/QuAC are in the
suite precisely because shared-passage QA keeps history-dependence high while difficulty varies.
Before trusting a new benchmark, check the spread of `score_drop` across turns within a
conversation — near-zero spread means no routing signal, whatever its task taxonomy says.

### Related work this project must differentiate from

- **MTRouter** (ACL 2026, arXiv 2604.23530) routes per turn under a **dollar** budget
  (`max E[S_final] s.t. Σc_t ≤ B`, B = $2/episode). It **never measures latency**, and treats
  prompt-cache effects qualitatively only — they are in neither the objective nor the reported
  costs. Quantifying exactly that is this project's contribution. Read from the paper and its
  code on 2026-11-23, so the comparison is stated correctly:
  - **Greedy per turn**, like us: `argmax_a ŝ(h_t, a)`, no planning. ŝ regresses the episode's
    *terminal* score (MSE, offline, on random-router and single-model trajectories).
  - **The budget is only a hard stop** in the agent loop. The router has no remaining-budget,
    turn-index or current-model input, and its decision has **no cost term**: cost reaches it only
    through which training episodes ended well. So it has no knob to sweep.
  - ŝ = MLP over [frozen Qwen3-Embedding-0.6B of the history ; a learned model embedding].
  - Benchmarks are ScienceWorld and HLE; six API models; a switch re-sends the whole history as
    text. The limitations section concedes that switching "could inadvertently increase latency"
    by losing the KV cache, with switch counts as the only evidence.
  - Official code: `github.com/ZhangYiqun018/MTRouter` (MIT). No checkpoints or trajectories are
    released, and its README's learned-router command does not run.
- **KV-Lingo** (arXiv 2609.32610) is the closest prior method: linear maps, one per target layer,
  applied per token to K and V — the same architecture as our ridge, but fitted by **distillation**
  against the target's own next-token distribution rather than closed form. It already runs a
  multi-turn repeated-switch experiment (Qwen3-4B/8B, 10 CoQA turns, also QuAC and
  MultiChallenge), and its "alternated" strategy — each model keeps its own cache, translating
  only tokens generated since the last switch — is essentially our `hybrid_N` / `resume_N`.
  It reports translation quality **varies by task type**: it "fails on long context, mostly on
  RULER" while short-context tasks come within ~0.01 of the native cache.
  **So our differentiator is not the translator — it is the per-turn quality-aware decision and
  the measured TTFT.** Expect to be asked why ridge rather than distillation; see
  `translate/ridge.py`.

## Turn record

One JSONL line per **conversation × turn × condition**. Everyone reads and writes this. The
pydantic model is `kvroute/schema.py::TurnRecord`; it is the single source of truth and it
validates — do not hand-build these dicts.

```json
{
  "conv_id": "bfcl_mt_0042", "benchmark": "bfcl_v4_mt", "turn_idx": 3,
  "task_type": "function_call", "history_tokens": 4180,
  "src_model": "llama-3.2-3b", "tgt_model": "llama-3.1-8b",
  "condition": "translated", "translator": "ridge_k8",
  "ttft_ms": 41.2, "prefill_ms": 38.0, "translate_ms": 3.2,
  "output": "...", "task_score": 1.0,
  "kl_cold_vs_cond": 0.012, "nll_ref": 1.07,
  "probe": {"rel_l2_64": 0.21, "cos_64": 0.93},
  "seed": 0, "git_sha": "abc123"
}
```

Field notes:

- `condition` — `warm` | `cold` | `translated` | `text` | `nohist` | `hybrid_N` | `resume_N` | `recompute_S`. `N` lives in the string
  (`hybrid_64`) and is read back via the `.hybrid_n` property; `S` via `.segment`. `.is_translating` is true for
  `translated`, every `hybrid_N` and every `recompute_S`. **Ask `schema.is_translating_condition`**, never match
  prefixes: labels/ and route/ all do, so a new translating condition cannot be missed by one stage.
  `recompute_S` records are kept out of the router's tables by living in their own files (the
  `labels_recompute_*` configs); predict/ ignores them (`condition_kind` is `recompute`, not in LOSSY_KINDS).
- `src_model` / `tgt_model` — **slugs**, not HF ids; the mapping is `schema.MODEL_SLUGS`. An
  unregistered slug is a validation error, so typos cannot reach the data.
- `translator` — e.g. `ridge_k8`. Set iff the condition translates.
- `rollout` — **which model generated the assistant turns of the history**. `src` is the
  escalation trajectory (`cold`/`translated`/`text`/`hybrid_N` live here); `tgt` is the target's
  own trajectory, the only one where `warm` exists and where the `always_large` baseline comes
  from. Part of `key`, so the two passes never collide on resume. `ROLLOUT_CONDITIONS` in
  `labels/run.py` says which conditions are defined on each. A third value, `live`, marks records
  from `route/live.py`: the history is whatever a policy's routing produced. They are never labels
  (`route/table.py` skips them) and they live in `kvroute/data/live/`, outside the `labels_*` globs.
- timings are **milliseconds**, all non-negative. `prefill_ms` counts whatever was **not** already
  cached and so always includes this turn's prompt — `warm`'s saving is the history, not the
  prompt, so its `prefill_ms` is small but non-zero. `prefill_tokens` records how many tokens that
  covered, so route/ can model cost in tokens rather than in milliseconds measured on one GPU.
- `probe` — cheap cache-geometry signals over the last 64 positions (`rel_l2_64`, `cos_64`):
  translated vs. true KV. These are predictor *inputs*, not quality measurements.
- `features` — any other per-turn predictor inputs. **Must be computable before the router
  commits to a condition.** A post-hoc quality signal in `features` or `probe` is a leak, not a
  strong feature.
- `nll_gold` / `delta_nll_gold` — mean per-token NLL, under this condition, of the benchmark's
  **gold** answer (its tokens as the target's reply, end-of-turn included, capped at
  `gold_tokens`), teacher-forced from the same starting state as the KL pass; and its difference
  from cold's on the same turn and rollout (0 for cold). The three quality signals answer
  different questions: `kl_cold_vs_cond` "does it think like cold?", `score_drop` "did its
  written answer get worse?", `delta_nll_gold` "did the right answer become less likely?". The
  last is continuous like KL but anchored to correctness like F1, so it is the tie-breaker when
  those two disagree. Compare deltas, never absolute `nll_gold`: a verbatim QuAC span is unlikely
  under any model. `None` when the turn has no gold.
- `score_drop` — `reference_score − task_score(this)`. Absolute scores are never normalised across
  benchmarks — one point of bfcl and one of mrcr are not the same thing — so the label is built
  from *degradation against a same-turn reference*, which is unit-free by construction and cancels
  turn difficulty exactly.
- `score_reference` — **which** reference, because escalating and downgrading need different ones.
  Escalating, `'cold'`: cold on the target is both the handoff reference and the quality ceiling.
  Downgrading, the **stronger model's slug**: those two come apart, and scoring a downgrade against
  the small model's own cold answer would call it safe whenever the translation was merely faithful
  to a worse answer. One consequence to expect: on a downgrade, `cold`'s own `score_drop` is
  **not** zero — it is the pure capability cost of being on the smaller model, cleanly separated
  from any handoff loss. `kl_cold_vs_cond` always references the condition's own target, in both
  directions.
- `is_safe` — derived label: this handoff did not cost us the turn. Written by `labels/` from the
  config's `safety:` block (`labels/safety.py`), predicted by `predict/`. `None` until labelled.
- `label_rule` — **how** `is_safe` was derived, e.g. `score_drop<=0.0 and kl<=0.05`, or
  `kl<=0.05 (no task_score)` when the benchmark scored nothing. Always set together with
  `is_safe`, so a row's label is never ambiguous and `predict/` can filter on the rule it trusts.
- `seed`, `git_sha` — per line, so records stay traceable after runs are concatenated.

Rules the model enforces (see `tests/test_schema.py`, which is the executable form of this list):

- unknown fields are rejected — a typo fails loudly instead of vanishing
- `warm` and every `resume_N` require `src_model == tgt_model` — the target continues from its
  **own** cache (`reuses_own_cache`)
- `warm`, `resume_N`, `cold` and `nohist` run no translator (`translate_ms == 0`, `translator is None`)
- translating conditions require both a `src_model` and a `translator`, and `src_model != tgt_model`
  (translating a cache into its own model is the identity — that is `warm`)
- `cold` is the reference, so its own `kl_cold_vs_cond` must be `0.0` or `None`, and so must its
  `score_drop` **when** `score_reference` is `'cold'` (see above for why a downgrade differs)
- `is_safe` and `label_rule` are set together or both `None`; a `score_drop` needs a
  `score_reference`
- `turn_idx == 0` must be `cold` with `history_tokens == 0` — there is no history to hand off

There is deliberately **no `split` field**: see below.

## Translation (`translate/`)

`ridge.py` holds the translator. `fit()` collects paired per-head K and V from both models **on the
same tokens** and solves a centered ridge per target layer; `apply(src_cache)` returns a
target-shaped HF `DynamicCache`; `save`/`load` use safetensors plus a JSON sidecar.

**Per layer and per head.** The solve runs once per target layer over all its target heads. That is
not an approximation — in a multi-output ridge the output columns are independent, so the columns
of `W` for head `h` *are* the per-head closed-form solution, and sharing one Gram factorisation
across a layer's heads is what makes an 80-layer target affordable. `head_map(lt, h, kind)` returns
that per-head map; `fit_r2[kind][lt][h]` is its per-head R².

**Two fit modes**, because the 70B does not fit beside its own statistics. Both honour
`fit.max_tokens` (sharded mode used to ignore it and capture every calibration text to disk), and
both take `--stats-device` to keep the moments off the model GPU:

| mode | what is resident | use |
|---|---|---|
| `memory` | both models + moments | 3b → 8b |
| `sharded` | one model at a time; moments accumulated against on-disk shards; the ridge solved with no model loaded | 8b → 70b |

`estimate_fit_memory()` prints the budget *before* anything large is loaded, so an over-budget fit
fails in seconds instead of OOMing an hour in. Run `--estimate-only` to just see the numbers.
Calibration subsamples tokens at `stride=4` and excludes BOS; position 0 of a translated cache uses
the target's own BOS KV, which is a constant and so costs nothing at switch time.

**Calibration texts must be chat-formatted.** Every labelling history is a chat template —
`<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>` around each message — and a fit that never
sees those tokens cannot translate them. The first 3b → 8b fit (2026-11-14) was calibrated on
UltraChat with the message contents **joined into plain text**. It passed the sanity test (NLL
+1.1% of cold, on plain text too) and then scored CoQA translated KL **~1.0**, worse than `text`.
`python -m kvroute.translate.diagnose` located it: ordinary tokens translate equally well in both
formats (relative K/V error 0.26/0.58 chat vs 0.25/0.56 plain), while every special token comes out
at **~1.0/1.15** — no better than writing zeros — worst at `<|end_header_id|>`, the token that says
whose turn it is. Next-token NLL over history text barely notices (−5.5% / −2.5% vs cold, n = 3);
the answers conditioned on that history do. So: `python -m kvroute.translate.stage_calib` writes
`ultrachat_{train,test}_sft_chat.jsonl` as `{"messages": [...]}` rows, `load_calib_texts` keeps
them as messages, and `ModelPair.encode` applies the **target's** chat template — the same
rendering `labels/run.py` hands both models (Llama 3.2's own template stamps today's date into the
system header, so `assert_same_tokens` compares tokenizers on that one rendering, not two
templates). The sanity test now reads the chat held-out file and **asserts special-token KV
error < 1.0**, because NLL alone missed this. Special tokens are ~5% of positions and outliers, so
a chat-calibrated fit may still underfit them — rerun `diagnose` after every refit. That first
translator is not usable for labelling; neither are any records made with it.

**Calibration texts are shuffled at the pinned seed** (`load_calib_texts`). The staged file is
written in blocks — 12,000 natural chats, then 4,000 concatenated long ones — and the fit stops at
`fit.max_tokens`, which a file-order read reaches around text 7,300, inside the first block. The
first 3b → 8b fit (2026-11-14) ran before this fix and so saw **natural chats only**; say so if its
numbers are used, or refit. The log's `calibration mix:` line shows the mix. Note also that
`--max-len 2048` truncates every text, long ones included, so no fit on a 24 GB card covers
positions past 2,048: the full-vocab logits of a 16k-token forward pass alone would not fit.

`apply()` is timed end to end (CUDA synchronised) and leaves the result in `last_translate_ms` —
that is the number `TurnRecord.translate_ms` records.

## Labelling (`labels/`)

`run.py` rolls the **source** model forward turn by turn so the history a handoff carries is the
history the source actually produced, then answers each turn t ≥ 1 with the target under every
condition. `ttft_ms` is the wall time from "the turn arrives" to "the first response token exists",
so it includes translation or summarisation, the prefill and the first decode step;
`translate_ms` and `prefill_ms` are its components (`translate_ms` carries the summariser's time
for `text`). `kl_cold_vs_cond` is the mean per-token KL(p_cold ‖ p_cond) over the first 64 tokens
of the **cold** response, teacher-forced, so every condition is judged on one token sequence.

It is resumable (records already on disk are skipped; `cold` is still recomputed when another
condition at that turn needs the KL reference), shardable with `--shard i/n` into one JSONL per
shard, and `--dry-run` does 5 conversations with short decodes into a `.dryrun` file.

**`is_safe` is derived, not guessed** (`labels/safety.py`). `score_drop ≤ ε AND kl ≤ κ`, with ε
per benchmark since the scales differ. On a binary-scored benchmark `score_drop ∈ {−1,0,1}`, so it
carries little gradation and KL is the continuous surrogate — which is exactly the relationship
T1 measures. When a benchmark scored nothing the rule falls back to KL alone and `label_rule` says
so, so the two label definitions are never silently mixed. `predict/` can classify `is_safe` *and*
regress `score_drop` from the same record; predicting the **absolute** score is the one option to
avoid, since it mixes turn difficulty (which the router cannot control, and which dominates the
variance) with handoff loss (which it can).

**Two rollout passes**, because the conditions are not all defined on the same trajectory
(`ROLLOUT_CONDITIONS` in `labels/run.py`):

| rollout | conditions | why |
|---|---|---|
| `src` | cold, translated, text, hybrid_N, nohist | the target has nothing cached, so it must be handed the history (`nohist`: the floor, which drops it) |
| `tgt` | cold, **warm**, **resume_N** | the target generated its own history, so it has a cache to reuse; translating from it into itself is the identity |

Run `--rollout src` and `--rollout tgt`; they write separate files
(`labels_primary.src.jsonl`, `labels_primary.tgt.jsonl`, both caught by the `labels_primary*.jsonl`
globs). The target pass is what produces real `warm` numbers and the always-large baseline, and
comparing `cold` at the same turn across the two bounds the simulator's path-dependence — route/
replays per-turn records as if a turn's cost and quality were independent of how earlier turns were
routed, which is an assumption, not a fact.

Observed and worth knowing: `warm` is **mathematically** lossless — a token's KV depends only on the
tokens before it, so a prefix cache holds exactly what a fresh prefill would compute — but **not
numerically**. In bf16 its KL to cold measured **1e-4 – 7e-4** (3b → 8b, `tgt` dry run, 2026-11-13;
an earlier note said ~1e-9, which this did not reproduce). The cause is summation order: `cold`
recomputes the history in one batched prefill, while `warm`'s cache was built a token at a time
as the target generated it, and different kernel shapes round differently. Treat **~1e-3 as the
KL noise floor**: no ranking below it means anything, and a translated KL under it is
indistinguishable from exact. κ = 0.05 sits 100× above, so labels are unaffected. Say "lossless up
to bf16 rounding" in the paper, for `warm` and `resume_N` alike. To confirm on new hardware, rerun
the `tgt` dry run in fp32: warm's KL should fall to ~1e-7; if it stays near 5e-4, suspect a
misaligned cache. `_clamp_kl` zeroes negative values inside `1e-5` and raises beyond it, because a
genuinely negative KL means the teacher-forced positions are misaligned.

**The shared system-prompt prefix is resident on the target** (`shared_prefix_resident: true` in every
labels config). An adapter declares the part of the system message all its conversations share
(`conv.meta["shared_prefix"]`; CoQA/QuAC: the answer-format instruction, before the passage), and
`translated` / `hybrid_N` overwrite those positions with the target's own exact KV — computed once
per benchmark, untimed, as any prefix cache would hold it; exact because causal KV depends only on
earlier tokens. Only the conversation-specific part (passage + turns) is translated. Why: with the
whole system message translated (2026-11-18, chat-calibrated translator), CoQA `translated` matched
cold's F1 (0.651 vs 0.655) but QuAC fell to 0.16 against 0.43, and the outputs showed why — right
content, wrong form: "There is no information in the passage about …" for the required literal
`CANNOTANSWER`, numbered lists for verbatim spans. The format instructions reached the target only
through the translator and were lost; `hybrid_N` recovered (F1 ~0.40) by giving the most recent,
correctly formatted answers exactly. **State this assumption in the paper.** Records made before it
used a different handoff for the same condition name — move them aside rather than resuming into
them (resume skips by key, not by config).

`resume_N` needs a history longer than `N`; on shorter ones it would be `cold` and is skipped with
a `[skip]` line, so the dry-run fixture (60–220-token histories) never exercises `resume_256`.
CoQA/QuAC do.

**Splits are not optional.** With no `--split`, `run.py` labels every conversation, test included,
and a benchmark with no `splits/<benchmark>.json` is silently unfiltered. Pass `--split` explicitly
for anything that tunes on its output (the T1 pilot uses `train`).

**Timings are the median of repeated, warmed runs** (fixed 2026-11-23). Every labels config has
`timing: {warmup: 2, repeats: 5, report: median}`, and until this date `run.py` never read it: each
`ttft_ms` / `prefill_ms` / `translate_ms` was **one unwarmed reading**. Now only the handoff (give
the target the history, prefill, first token) is run `warmup + repeats` times and each field is the
median of the last `repeats`; the decode, the KL pass and the gold NLL still run once, so quality
fields are unchanged (`tests/test_labels.py` checks they are identical). `warm` / `resume_N` start
every repeat from a fresh copy of the target's cache, made outside the timer. `text` summarises
once per turn — seconds of decoding, already precise — and that time is added to each repeat's
TTFT. A file's `RunMeta` notes say which protocol made it (`timing: median of 5 after 2 warmup` or
`single shot, no warmup`). **Records made before this fix carry single-shot timings**: their quality
fields are fine, their timings are provisional, and resume will not replace them (it skips by key),
so move them aside to re-time.

Why the single-shot H200 records read `warm` (55 ms) slower than `cold` (23 ms), and `src` cold
(59 ms) slower than `tgt` cold (23 ms): **a one-time cost per new sequence length** (~35 ms), paid
by the first forward of a shape the process has not run before. `tgt` cold is fast only because
`rollout_turn` had just run the target on exactly `hist + prompt`; `src` cold, `warm`, `resume_N`
and every translating condition always meet a new shape. The H200 records show it directly: `text`
prefills are bimodal (~22 vs ~57 ms), and the fast ones are exactly the 15 whose length the target
had already run (0 of the 48 slow ones). The likely mechanism (inferred, not checked on an H200) is
cuDNN SDPA, which recent PyTorch can prefer on Hopper and which builds an execution plan per shape:
forcing it on an A40 (2026-11-23)
reproduces the pattern (warm 588 ms single-shot vs 35 ms from the second repeat), and on the A40's
default backends the anomaly does not occur (warm 36, resume_256 77, cold 95 ms at ~460 tokens).
A server does not pay this per request, so it is not a handoff cost: `timing.warmup >= 1` removes
it, and `run.py` warns when warmup is 0. Not yet re-measured on an H200. Separately, the
resident-prefix splice (a copy, ~3 ms per translating record on the H200) used to sit inside the
TTFT clock; it is now timed and excluded.

**Timings from a shared GPU are not results.** Under MPS another process's kernels run alongside
ours, so `ttft_ms` / `prefill_ms` / `translate_ms` are contaminated; quality fields are not
(greedy decoding, `temperature: 0`). Quality can be labelled on a shared card; timings must come
from a dedicated one. Model placement matters for timing too: putting source and target on
different GPUs adds a cross-GPU copy of the source cache to `translated` / `hybrid_N` (~450 MB at
4k tokens of 3B history — ~18 ms over PCIe 4.0 x16, ~70 ms over x4), a real cost for 8b → 70b that
must be measured under a stated placement, never on an unrepresentative link.

`validate.py` is **exhibit T1**: Spearman ρ between KL and the task-score drop, per benchmark and
condition, with a permutation p-value. If KL does not track the score drop, KL is the wrong label
and predict/ needs a different one — that is a finding, not a failure. `calibrate_kappa` also
sweeps KL thresholds against `is_safe` (Youden's J) and scores the configured κ.

**T1 treats the conversation as the unit** (fixed 2026-11-18). Turns of one conversation share a
passage and a history, so they are not independent: the p-value now permutes `score_drop` **within**
each conversation, and rho carries a 95% **conversation-bootstrap** interval. `n_conv` is the
sample size to quote, and `underpowered` means fewer than 8 conversations, however many turns. The
old turn-level shuffle (`perm_pvalue` without `groups`) is kept for comparison only;
`tests/test_labels.py` builds data correlated only through a per-conversation offset, which it
calls highly significant and the within-conversation test does not. Still: read T1 per condition,
never pooled — `text` alone has both high KL and large drops, which manufactures rho — and check
how many turns have a non-zero `score_drop`: on CoQA most are 0, and rho over mostly ties says
little either way (a bootstrap where rho is undefined in most resamples reports no interval).

The first pilot (2026-11-20, 40 train conversations per benchmark, both rollouts) found exactly that:
rho_F1 between 0.13 and 0.24 where significant, with 82–92% of turns at a drop of 0. So T1 has two more
columns (added 2026-11-20):
- **`rho_NLL`** is Spearman(KL, ΔNLL of the gold answer), with its own conversation CI and p.
  It is continuous, so it ranks the turns that F1 scores as ties.
- **Below the noise floor**: any condition whose **median KL < 1e-3** (`KL_NOISE_FLOOR`, see the
  bf16 note above) is flagged `below KL noise floor` and shown with no rho. `warm` and `resume_N`
  always land here.

  The pilot printed a "significant" ρ = −0.09 for CoQA `resume_256` that was pure rounding noise.
  The rhos are still written to the CSV.

`validate.py` groups by `condition@rollout`, so a condition is only ever judged against the cold
record of its own trajectory.

## Predictor (`predict/`)

`train.py` is **exhibit F3** and T2's feature ablations: per model pair × lossy condition
(`translated`, `text`, `hybrid_N`, `src` rollout only), it classifies `is_safe` and regresses
`delta_nll_gold`. Its inputs are the feature sets in `configs/predict.yaml`, built by
`features.py`. Hyperparameters are chosen on `dev`, or by conversation-grouped CV on `train` while
dev has no labels; `test` is scored, never selected on. F3's single number is `gap_closed`, the
share of the random-to-oracle area closed by the fraction-transferred curve. Outputs go to
`kvroute/data/predict/`: `summary.{json,csv}`, `predictions.jsonl` (dev and test, which route/
replays) and `models.pkl`.

**The recorded probe is a leak, so it is only an upper bound.** `probe.rel_l2_64` / `cos_64`
compare the translated cache with the target's own cache over the last 64 positions. That KV
depends on the whole history, so producing it costs a full cold prefill, which is exactly what a
handoff avoids. Feature sets using it (`oracle_probe`) are reported as `LEAKY upper bound` and are
never the headline model.

**The deployable probe is `tail_probe`** (plan item B1, added 2026-11-28; Exp 3b's tail probe, AUROC
0.81 for high-KL transfers on UltraChat). At every `src` turn that translates, `labels/run.py`
translates the history, lets the target prefill only the last P = `probes.positions` history tokens
on top of the translated prefix (`hybrid_P`'s own work), and compares the target's KV at those P
positions with the translated KV: `features.tail_rel_l2_P`, `tail_cos_P`, plus `tail_nll_P`, the
target's NLL of those tokens. `features.probe_cost_ms` is what it cost, outside every TTFT. The
values are the same on every condition of the turn, cold included. Feature group `tail_probe`, set
`cheap_text_tail`. `tests/test_labels.py` checks the target runs exactly P tokens, and that a
perfect translation scores zero error. Records made before it lack these fields (NaN, imputed).
`tests/test_predict.py` checks that no feature moves when an outcome field does, and that text
features never read a gold answer.

## Router and simulator (`route/`)

`simulate.py` replays **test** conversations under every policy × λ × μ and writes
`kvroute/data/route/route_sim.{csv,json}`; `figures/f4_frontier.py` plots it. Every learned policy
scores an option as `q̂(to) − ℓ̂(handoff) − λ·TTFT̂ − μ·cost(to)` and they differ only in which
handoffs they may use, so `ours` vs `mtrouter_cold` isolates pricing the handoff. q̂, ℓ̂ and the
latency fit come from **train** conversations only; ℓ̂ uses Part B's `predictions.jsonl` when present.
It needs **both directions** of a pair labelled (switches up *and* down, and each model's own
trajectory for `warm`). Two things to state in the paper: the simulator assumes **path
independence** (a turn's outcome depends only on who answers and how its context arrives), and
`resume` assumes the earlier cache is still resident. **Without μ, always_large is hard to beat**:
staying warm on the large model is the best quality and nearly the lowest TTFT, so routing down only
pays when the large model costs more per turn (`model_cost`), as in MTRouter's dollar budget.

**The MTRouter baselines** (added 2026-11-23). Call none of them "MTRouter" without the qualifier:

| policy | quality term | prices TTFT when choosing | what it is |
|---|---|---|---|
| `mtrouter_cold` | ours | yes | cold-switch router, latency-**aware**: stronger than MTRouter on the axis we claim |
| `mtrouter_blind` | ours | no (λ = 0) | the same, latency-blind; still billed the real TTFT. One point per μ |
| `mtrouter` | MTRouter's ŝ | no | upstream's estimator and argmax, retrained. No λ, no μ: one point |
| `mtrouter_q_blind` | MTRouter's ŝ | no | `ŝ − μ·cost`, cold switches: MTRouter given a cost knob |
| `ours_mtq` | MTRouter's ŝ | yes | ours on the same ŝ. Against `mtrouter_q_blind` only handoff pricing differs |

`route/mtrouter.py` is the only code of ours that touches upstream's (`third_party_mtrouter/`,
unmodified, commit `ee9e457`). Upstream's estimator, model encoder, history segmentation and greedy
rule are called as they are; **ours** are the training loop (upstream's recipe and hyperparameters,
on precomputed embeddings), the target (**this turn's** score, since CoQA/QuAC have no terminal
score), the data (single-model rollouts, no random-router trajectories) and the pool (local Llamas
with relative prices). State all four in the paper. Label records hold **no turn-0 answer**, so
rebuilt histories lack the first assistant message; the checkpoint records that and the live router
renders its histories the same way. Train it with `python -m kvroute.route.mtrouter` once both
directions' `tgt` rollouts exist, then add the three policies to `route_sim.yaml`.

**The live router** (`route/live.py`, added 2026-11-23, **not yet run on a GPU**) executes one
policy's choices on real models, so path independence is measured instead of assumed. It reuses
`policies.py` and the simulator's fitted estimates unchanged, and `LabelRunner.build_target_cache`
for every handoff (one runner per direction, both on one copy of each model). What it adds is the
cache state: each model keeps its KV cache and the token ids it covers, and what is reusable at a
new turn is the longest common prefix of those ids with the new history's. Three things about its
records:
- **Staying is rarely exactly `warm`.** The chat template re-tokenises the answer the model just
  generated, so the tail differs and "stay" is recorded as `resume_N` with a small N. Count
  `warm` and same-model `resume_N` together.
- **Timings are single readings**, one handoff per turn as when serving, not the median of
  repeats. The policy's decision time is in the run's JSON (`decide_ms`), not in `ttft_ms`.
- **A translated cache persists.** After `translated` / `hybrid_N` the target continues from
  translated KV on later turns (`features.cache_lossy_tokens`); the simulator treats those turns
  as lossless. `shadow_cold` runs an untimed cold prefill each turn, so `kl_cold_vs_cond` and
  `score_drop` show whether that loss compounds. After `text` nothing of the history is resident.

  On tiny models a stay or a switch-back resume matches cold to KL ~1e-8 (`tests/test_live.py`).

## Conventions

**Split by conversation, never by turn.** A conversation's turns are correlated; a predictor tested
on turns from a conversation it trained on is measuring nothing. 60/20/20 `train`/`dev`/`test`
per benchmark. The `conv_id` lists live in `splits/<benchmark>.json` and are **committed** — one
source of truth, which is why `TurnRecord` has no `split` field. Cross-validation inside `train`
groups by `conv_id` too. **The lists are fixed — leave them alone**; if a later change is truly
unavoidable, it gets its own commit saying why, and everything downstream re-runs. CoQA and QuAC
were fixed on 2026-11-14 (planned for 11-10, late because no adapter existed earlier; no record
predates them). Stratified by `task_type` × depth, so the splits match each other — but within a
split, long conversations dominate (CoQA ~94% have 8+ turns), so report downstream results per
depth bucket. `conv_id` must be unique per benchmark (it is the split key **and** the resume key);
`load_benchmark` enforces that for every adapter.

**Seeds are fixed.** The master seed is pinned in `configs/base.yaml` (`seed: 0`); every RNG
derives from it. It goes in each `TurnRecord` and each `RunMeta`.

**Every output file records its git sha and its config.** First JSONL line, or the `meta` key of a
JSON sidecar beside a CSV or PNG, as a `schema.RunMeta`: `git_sha`, `git_dirty`, `config_name`,
`config_sha256` (of the *resolved* config, after `base.yaml` is merged), `seed`, `created_utc`,
`kvroute_version`, and `host`/`gpu` for GPU runs. A number whose `RunMeta` says `git_dirty: true`
is not a result yet — flag it or re-run it clean.

**One YAML per experiment** in `configs/`, each starting from `base.yaml` via `defaults: base`, and
each declaring where it writes (`out:`). No parameters in argv that belong in a config.

**`labels/` is the only stage that measures quality.** Everything downstream reads its JSONL and
never re-measures. `route/`'s simulator replays records, so comparing policies costs no GPU time.

**`figures/` reads records and nothing else** — never a model, never the GPU, never a hand-edited
number. Each figure writes its source data next to the PNG.

## Layout

```
kvroute/
  schema.py     TurnRecord + RunMeta
  config.py     `defaults: base` merge, {interpolation}, config_sha256
  provenance.py git sha / RunMeta / the JSONL reader+writer every stage uses
  check_staged.py  reads every file of a staged checkpoint back (empty / truncated downloads)
  manifest.py   checksums + library versions of a fitted-model archive, verified on each pod
  translate/    A: pair.py (loading + compat checks), ridge.py (fit/apply/save/load),
                   shards.py (activations to disk), fit.py (CLI)
  labels/       A: run.py (conditions -> turn records), safety.py (the is_safe rule),
                   validate.py (exhibit T1), gap_probe.py (capability gap on gold history,
                   vLLM; --rescore), gap.py (the same on a downgrade's own-history records),
                   rebuild.py (how much / which part of a translated cache to rebuild),
                   budget.py (loss and TTFT across selector budgets)
  predict/      B: features.py (pre-commit inputs + leakage guard), train.py (F3, T2 features),
                   evidence.py / evidence_model.py (what to rebuild), selector_router.py (#9:
                   which selector, per turn),
                   evidence_neural.py (evidence rankers #2 and #3: dense, cross-encoder),
                   xenc_ranker.py (#3 served live: recompute_xenc, recompute_precisexenc),
                   evidence_3b.py / evidence_3b_eval.py / attn_ranker.py / attn_rows.py (#4, #5)
  bench/        D: base.py (the Conversation/Scorer contract + a jsonl adapter),
                   convqa.py (coqa + quac, token F1), splits.py (the splitter);
                   scienceworld / tau2 adapters                   -- stubs
  figures/      D: f1_handoffs.py (TTFT + quality per handoff),
                   f6_headline.py (the selector headline charts, from committed results),
                   f5_rebuild.py (how much / which part of a translated cache to rebuild),
                   f7_teaser.py (the report teaser, from results/fulltest_2026-12-06.csv)
  data/         gitignored: turn records, shards, fitted translators
configs/        one YAML per experiment, all inheriting base.yaml
splits/         committed conv_id lists, one file per benchmark
tests/          CPU tests on tiny Llamas; GPU tests marked `gpu`
tests/fixtures/ dryrun_conversations.jsonl, for --dry-run and the CPU tests
slurm/          env.sh + sbatch scripts for the HPC cluster (logs/ gitignored)
results/        committed reports of the main question's latest runs (fulldev, test05/20, rebuild)
plots/          their figures (f5_rebuild) and the benchmark-shape plots
archive/router/        the per-turn router's outputs, plots and runbook (code stays in kvroute/)
archive/preliminary/   exp1-3 (experiments/: the three pre-proposal experiments, frozen) and the
                       30-60-conversation selector studies superseded by fulldev. Not linted.
third_party_kvtransfer/    vendored, commit 0d39a44. RoPE and HF cache plumbing only.
```

The `scienceworld` / `tau2` adapters are **stubs**; their docstrings
state scope and owner. Fill them in, don't reorganise them. An unimplemented bench adapter raises
`NotImplementedError` naming its owner rather than returning an empty list, so it can never be
mistaken for "no data".

## Running things

```sh
make test      # pytest; GPU tests are marked `gpu` and skipped locally
make lint      # ruff check + format check
make fmt       # ruff autofix + format
make figures   # regenerate every figure from kvroute/data (fails until figures/ exists)
```

```sh
# fit a translator (add --estimate-only to just see the memory budget)
python -m kvroute.translate.fit --config translate_fit_primary
python -m kvroute.translate.fit --config translate_fit_secondary    # sharded, for the 70B
python -m kvroute.translate.fit --config translate_fit_secondary_down

# splits: report, then write (once; see splits/README.md)
python -m kvroute.bench.splits --benchmarks coqa,quac
python -m kvroute.bench.splits --benchmarks coqa,quac --write

# ground truth, then exhibit T1
python -m kvroute.labels.run --config labels_primary --dry-run \
    --jsonl tests/fixtures/dryrun_conversations.jsonl                         # plumbing only
python -m kvroute.labels.run --config labels_primary_convqa --split train --limit 2 \
    --rollout tgt --conditions cold,warm,resume_256                           # real-data smoke
python -m kvroute.labels.run --config labels_primary_convqa --rollout src --shard 0/4
python -m kvroute.labels.run --config labels_primary_convqa --rollout tgt --shard 0/4   # warm/resume
# labels_primary (all four benchmarks) runs once the scienceworld and tau2 adapters exist

# switching down: its own translator, and score_drop referenced to the stronger model
python -m kvroute.translate.fit --config translate_fit_primary_down
python -m kvroute.labels.run --config labels_primary_down --rollout src
python -m kvroute.labels.validate 'kvroute/data/records/labels_primary*.jsonl' --out /tmp/T1
# that glob also catches labels_primary_down: T1 keys records by model pair and splits rows per
# direction when it sees more than one, so the two are never mixed
```

Tests are plain `pytest` — `python3 -m pytest tests/test_schema.py -k hybrid` to narrow. They must
pass on a GPU-less laptop: anything needing CUDA is `@pytest.mark.gpu`, anything slow is
`@pytest.mark.slow`. The CPU tests build tiny randomly-initialised Llamas, including a
deliberately mismatched-KV pair, so the ridge mathematics and the cache plumbing are exercised for
real without a download. The Exp 3a reproduction is `tests/test_ridge_sanity.py`, marked `gpu`. It
tests the translator `translate.fit` wrote (override with `KVROUTE_SANITY_CKPT`), on UltraChat
`test_sft` chats that `python -m kvroute.translate.stage_calib` stages to
`kvroute/data/calib/ultrachat_test_sft_chat.jsonl` (the Hub is unreachable offline). Besides NLL
it checks the relative KV error on chat special tokens, which NLL cannot see:

```sh
pytest tests/test_ridge_sanity.py -m gpu -s             # `primary` (3b -> 8b) by default
KVROUTE_SANITY_PAIR=secondary pytest tests/test_ridge_sanity.py -m gpu -s
```

Local dev is an Apple Silicon Mac with no GPU (`pip install -e '.[dev]'`). Keep CPU-only code
importable without `torch`.

**transformers 4.x and 5.x both have to work.** The Mac has 4.x; a fresh GPU environment pulls
5.x (vLLM requires it), and the two differ in ways the CPU tests on the Mac cannot see. Two broke
the first GPU run: `apply_chat_template(tokenize=True)` returns a `BatchEncoding` dict in 5.x
(so `list()` of it yields its *keys*, which surfaced as `too many dimensions 'str'`), and
`Cache.crop(n)` rejects a positive `n` in 5.x. Go through `translate.pair.chat_token_ids` and
`translate.pair.crop_cache`, never the raw calls (`tests/test_chat_ids.py` pins both shapes).
Before the first GPU job on a new environment, run the CPU suite **there** too:
`CUDA_VISIBLE_DEVICES="" python -m pytest -q` — it takes seconds and catches this class of break
without spending GPU time.

### GPU: Runpod (current), or a Slurm cluster

Nothing under `kvroute/` is host-specific — it goes through `torch.cuda.is_available()` and
repo-relative paths. Only the provisioning scripts differ.

#### What to run next (from 2026-11-22, on Runpod)

`runpod_queue.sh` runs a whole pair end to end on a dedicated pod, in this order:

1. a **load check**: a few minutes, so a broken FP8 load fails before hours of fitting;
2. the **translator fit**, skipped if one is already on disk;
3. the **sanity test**;
4. **labels** for both rollouts on each split (`test` then `dev`, `LIMIT` = 20 conversations per benchmark).

With no offload on a dedicated card, the labels' `ttft_ms` / `prefill_ms` / `translate_ms` are
**real**. So one pass gives fits, quality labels and timings. If a step fails, the queue skips the
rest of that pair and moves on. It is resumable: rerun the same command. Progress is in
`logs/runpod_queue.log`, and each step's output in `logs/rq_<step>.log`.

**One pod, unattended: `runpod_all.sh`.** It calls `runpod_queue.sh` phase by phase in the
priority below:
1. 8b → 70b on test;
2. 3b ↔ 8b on **train** (`LIMIT_TRAIN`, default 40), then on test and dev;
3. 70b → 8b on test;
4. 8b ↔ 70b on dev and train.

After phases 2 and 4 it runs Part B (`predict/train.py`). `runpod_queue.sh` alone labels only
test and dev, but the predictor fits on train, which is why phase 2 adds train. The go/no-go below
still applies to phase 1. If 20 conversations per benchmark won't fit, rerun with `LIMIT_70B=10`.

**Priority: the 8B → 70B pair, if it can finish within a day; otherwise the 3B ↔ 8B pairs.**
It has never run, so whether it fits in a day is decided by measuring, not guessing:

1. **H200 pod** (141 GB: the 70B FP8 is ~70 GB, the 8B ~16 GB; an 80 GB H100 does not hold the pair),
   volume ~250 GB (93 GB of models + ~67 GB of fit shards, deleted after the fit):

   ```sh
   PAIRS=secondary SPLITS=test LIMIT=20 bash runpod_queue.sh
   ```

2. **Go / no-go.**
   - If `secondary_load` or `secondary_fit` fails and is not fixed within a couple of hours, stop
     and run the 3B ↔ 8B pairs on the same pod instead.
   - If `secondary_sanity` passes, wait an hour into `secondary_test_src` and count finished
     conversations:

     ```sh
     grep -o '"conv_id": *"[^"]*"' kvroute/data/records/labels_secondary.src.jsonl | sort -u | wc -l
     ```

     The step needs 40 (20 CoQA + 20 QuAC), and the `tgt` rollout takes about as long again. If that
     projects past a day, stop and rerun with `LIMIT=10`. Resume keeps every record already written.
3. Then, as time allows: `PAIRS=secondary_down` (the same pod), then the 3B ↔ 8B pairs.

   ```sh
   PAIRS="primary primary_down" bash runpod_queue.sh
   ```

   An H100 is enough for the 3B ↔ 8B pairs, so a second, cheaper pod can run them **in parallel**
   from the start if the budget allows. Pods share no files. Stage with `STAGE_70B=0` there.

**Rough timing**, an unverified extrapolation from the 3B/8B labelling: 8B → 70B on test at
`LIMIT=20` is roughly 12–18 h including setup and the fit, so one direction fits in a day and both
directions probably do not. Flag **FP8** wherever 70B numbers appear.

#### Setting up a pod

```sh
git clone <repo> && cd CS2420project
HF_HOME=/workspace/hf KVROUTE_ENV=/workspace/venv bash setup_cluster.sh
source /workspace/venv/bin/activate
read -s HF_TOKEN && export HF_TOKEN          # the account must have accepted the meta-llama licenses
HF_HOME=/workspace/hf bash stage_models.sh    # STAGE_70B=0 for a 3B/8B-only pod
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
PAIRS=... bash runpod_queue.sh                # inside tmux
```

- The queue runs the CPU test suite first: the pod gets transformers 5, the Mac 4.x. To reproduce a pod
  failure on the Mac, use a native arm64 Python (`/opt/homebrew/bin/python3.12`): the x86 miniconda tops
  out at torch 2.2.2, which transformers 5 refuses. transformers 5.2x renamed `run_compressed` to
  `dequantize` (inverted); `translate.pair.quant_kwargs` passes whichever the installed version takes.
- **The queue stops its own pod when it exits**, finished or failed (`STOP_POD`, default 1 when
  `RUNPOD_POD_ID` is set): the GPU is released and `/workspace` is kept, so a rerun resumes. Added
  2026-11-28, after `cpu_tests` failed 3 minutes in and the pod sat idle at the H200 rate for 8 hours.
  The in-pod stop has not run on a real pod yet; check the queue log's last line.
- **Setup installs a pinned set** (`pod-constraints.txt`, Linux x86_64 / Python 3.12; the CPU suite passes
  under it) and is no longer quiet: it downloads ~4.3 GB, so expect progress bars for a few minutes, not a
  blank screen. Low CPU during setup means downloading, not stuck; judge a hang by whether
  `du -sh ~/.cache/uv` grows over a minute. On 2026-11-28 one EUR-IS-4 pod made no progress for 22 minutes
  with the venv on `/workspace` (a network volume; a file lock there is the unconfirmed suspect). If that
  happens, put the venv on local disk (`KVROUTE_ENV=/root/venv`, rebuilt after a stop) or change data center.
- **The repo is private**, and GitHub takes no account password for git. Without a token on the pod,
  send the code as a bundle: `git bundle create CS2420project.bundle HEAD main` and
  `runpodctl send` it, then `runpodctl receive <code>` and `git clone CS2420project.bundle` on the pod.
- **Terminate** a pod when done, don't just stop it. A stopped pod's disk keeps billing (once $21 of
  idle disk against $11 of real work).
- **Records already on disk are skipped.** The 3B ↔ 8B records made earlier on a shared GPU (see
  below) belong in another folder, e.g. `kvroute/data/records_sharedgpu/`. In
  `kvroute/data/records/`, the pod would skip those turns and never time them.
- Do copy the earlier 3B ↔ 8B translators into `kvroute/data/translators/`. The queue reuses them
  instead of refitting, so old and new records share one translator.
- The secondary fits cap calibration at **150k** captured tokens, against primary's 2M. The sharded
  fit writes both models' fp16 K/V to disk (~450 KB per token for 8B + 70B), so 2M would be
  ~900 GB. Say so when comparing pairs.
- The older `archive/preliminary/setup_pod.sh` (root, always-online, downloads inline) is legacy: Exp 1–3 only.

#### Pods: code and venv on /root

On a 2026-11-29 A40 pod, `/workspace` refused `chmod`: `git clone` there failed with `chmod on
.git/config.lock failed: Operation not permitted` (Audrey saw a venv hang there the day before).
So put the code and the venv on the container disk, which a stop wipes (rebuilt in minutes), and
keep only models and outputs on `/workspace`, through links. Give the container disk ~60 GB for the
vLLM venv. Open tmux first, so setup survives a closed browser tab.

```sh
tmux new -s run
cd /root && git clone -b <branch> /workspace/CS2420project.bundle CS2420project && cd CS2420project
HF_HOME=/workspace/hf KVROUTE_ENV=/root/venv bash setup_cluster.sh
source /root/venv/bin/activate
read -s HF_TOKEN && export HF_TOKEN
HF_HOME=/workspace/hf STAGE_70B=0 STAGE_CALIB=0 bash stage_models.sh   # STAGE_CALIB=1 to fit translators
mkdir -p /workspace/results/logs /workspace/results/data/gap_probe_convfinqa   # targets first:
ln -s /workspace/results/logs logs                    # a link to a missing folder breaks mkdir
ln -s /workspace/results/data/gap_probe_convfinqa kvroute/data/gap_probe_convfinqa   # one per output dir
export HF_HOME=/workspace/hf
CONFIG=gap_probe_convfinqa bash runpod_gap_probe.sh  # e.g.: CPU suite, the probe, the table, stop
```

- **Getting the code there:** a git bundle (`git bundle create CS2420project.bundle <branch>`)
  uploaded through JupyterLab carries no credential. GitHub instead needs a **classic** token:
  fine-grained ones cannot reach a repo owned by another personal account, and a classic `repo`
  token opens every repo you can access, so revoke it after.
- **`runpod_gap_probe.sh`** stops the pod like the queue, after `HOLD_MIN` (20) minutes to copy
  results off (`touch logs/KEEP_POD` keeps it up; `HOLD_MIN=0` for an unattended night). Both it and
  `runpod_rebuild.sh` **delete a `logs/KEEP_POD` left by an earlier run** at start: `logs/` lives on
  `/workspace`, and on 2026-11-30 the pilot's KEEP_POD was still there and would have kept the pod
  up all night.
- **The in-pod stop, 2026-11-30:** `runpodctl` on the pod (1.14) answered `Unauthorized` / 401 to
  `get pod`, with the pod's own key and with an account key, so the preflight warned; yet the run's
  log ends at `stopping pod` with no failure after it, which is what a successful stop looks like
  (the process dies with the pod). Not yet confirmed from the console. Whether the account key was
  set to Restricted or All when it got the 401 is not known; `runpodctl` uses the GraphQL API, which
  a Restricted key may not cover, so create one with **All** and delete it, and the `RunPod-Key-Go`
  SSH key that `runpodctl config` registers, after the run.
- **Three things `/workspace` broke on 2026-11-30, now handled:** uv's cache had defaulted to
  `/workspace/.cache/uv`, where unpacking a wheel failed on `chmod` (`setup_cluster.sh` now puts it
  beside the venv); `hf download` onto `/workspace` left **every file of the 3B and the 8B empty**
  without failing, so the labels run died on "config.json is not a valid JSON file"
  (`stage_models.sh` now downloads with Xet off, which fixed it, and reads every file back with
  `python -m kvroute.check_staged`, which the rebuild preflight also runs); and the stale KEEP_POD
  above. In the web terminal, paste with Ctrl+Shift+V: Ctrl+V can paste nothing, which `read -s`
  hides.

#### Records made before the Runpod pass

The 3B → 8B pilot and the first test/dev labels, the 8B → 3B fit and its labels, and both
3B ↔ 8B translators were produced on a **shared 24 GB GPU**, with the translator offloaded.
- Their **quality fields are valid**: greedy decoding, `temperature: 0`.
- Their **timings are not results**: other jobs shared the card, and offload adds a host → GPU copy
  to `translate_ms`. Every file's `RunMeta` records where it ran.

#### On a 24 GB card

This applies to 24 GB Runpod cards as well.
- **Labelling.** 3B + 8B in bf16 is ~22.4 GiB, so the run needs an essentially empty card. Grep every
  log for `[skip]`.
- **The ridge fit.** Neither mode fits on the GPU alone:
  - `memory` adds ~15 GiB of K+V statistics to both models (~31 GiB in total);
  - `sharded` holds the 8B plus one kind's statistics (~24.4 GiB).

  Use `memory` with **`--stats-device cpu`**. The moments go to host RAM, fp32 either way, so it is the
  same fit. Cap the CPU threads with `OMP_NUM_THREADS`. `--estimate-only` prints the whole budget and
  a fits / does-not-fit verdict.
- **Applying the translator.** Its maps are 2 GiB fp32 and OOM beside the pair, so pass
  `--translator-offload`. It is exact (`tests/test_ridge.py` checks it is bit-identical), but
  `translate_ms` then includes the transfer, and the `RunMeta` notes say so.

#### Syncing code to a remote GPU host without git

- **Code goes one way.** Edit and commit on the Mac, then `rsync` *including* `.git`, so that
  `RunMeta.git_sha` is real. Exclude `kvroute/data`, `logs`, `*.egg-info` and `__pycache__`.
- **Bring outputs back by file**, never by whole tracked folder: `splits/*.json`, not `splits/`.
- `rsync` copies **from its first path to its second**. Reversed, it overwrites the Mac's files
  **and its `.git`**. So commit and push before syncing in either direction.
- Excluding `kvroute/data` skips the tracked `.gitkeep`. Restore it with
  `git checkout -- kvroute/data/.gitkeep`, or every run records `git_dirty: true`.
- With git on the host (as on a pod), just `git pull` instead.

#### Slurm cluster

**Slurm.** Two steps on a **login** node, then batch jobs:

```sh
HF_HOME=/scratch/$USER/hf bash setup_cluster.sh    # venv, no root; refuses HF_HOME inside $HOME
HF_TOKEN=... HF_HOME=/scratch/$USER/hf bash stage_models.sh

sbatch slurm/fit_translator.sbatch translate_fit_primary
sbatch slurm/label.sbatch labels_primary_convqa src   # array: one shard per task (the default config)
sbatch slurm/label.sbatch labels_primary_convqa tgt   # offload is automatic; extra args go to run.py
```

Three cluster facts the scripts encode, each of which otherwise costs a day:

- **Compute nodes have no internet**, so `slurm/env.sh` sets `HF_HUB_OFFLINE=1` and everything is
  staged first. That includes the ridge **calibration texts**: `fit.py` otherwise streams
  UltraChat from the Hub, which cannot work offline, so `stage_models.sh` dumps them (chat format,
  via `translate.stage_calib`) to `kvroute/data/calib/ultrachat_train_sft_chat.jsonl` and the
  sbatch passes `--texts-jsonl`.
- **`HF_HOME` must not be `$HOME`.** The three checkpoints are ~93 GB (3B ~6, 8B ~16, 70B-FP8
  ~71) against a typical 20–50 GB home quota, and filling a home quota wedges the account rather
  than failing cleanly. `setup_cluster.sh` hard-refuses a path under `$HOME`. Watch for scratch
  purge policies — the cache can vanish between sessions.
- **Jobs die at the wall clock.** `--requeue` plus `run.py`'s skip-existing resume means a killed
  task resumes where it stopped, and one JSONL per shard means array tasks never contend. This is
  what makes a 12-hour limit survivable.

**FP8 and the GPU generation.** `RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8` needs Hopper or Ada
(sm_89+). On H100/H200 it is correct and fits one card. **On A100 (sm_80) there is no native FP8**
— vLLM refuses it or silently dequantizes to bf16 and OOMs past 80 GB — so an A100 cluster needs
bf16 70B across 2 cards or an int4 quant, which changes `MODEL_SLUGS`.
