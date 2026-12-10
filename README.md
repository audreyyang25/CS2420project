# Question-aware selective recompute for translated KV caches

CS2420 final project. When a conversation moves from Llama-3.2-3B to Llama-3.1-8B, the 8B can
skip re-reading the history: a ridge translator maps the 3B's KV cache into the 8B's. That is fast
but lossy. Recomputing a small part of the translated cache exactly repairs most of the loss. This
repository asks **which part**, and answers it with selectors that read this turn's question,
trained on the human evidence annotations of three conversational QA benchmarks.

This README covers how to set up the benchmarks and splits, how to build each selector, and how
to run them on Runpod. [RUNBOOK.md](RUNBOOK.md) has the step-by-step pod commands. RESULTS.md has
every number, with the command that produced it.

## Where this started: routing

The original goal was a per-turn **router**: at each turn, choose which model answers and how the
history reaches it (stay warm, resume a cached prefix, re-read cold, or translate the cache). It
is built (`archive/router/`) but was set aside on 2026-12-05. Routing only pays when the larger
model is clearly better, and the pair we could afford has no such gap:
- On CoQA and QuAC the 3B scored *higher* than the 8B.
- On ConvFinQA the 8B led by only +5.3 points [−0.6, 11.2].

A pair with a real gap (8B → 70B) needs an H200 to hold both models. That was too expensive to
label at the scale the router needs. The translation and repair step is useful on its own, so
the project narrowed to it. `archive/README.md` lists what was set aside.

## Setup

Python 3.12 or later, from a clone:

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'     # torch, transformers, scikit-learn, matplotlib, pytest, ...
make test                   # ~800 CPU tests on tiny random Llamas, ~20 s; GPU tests are skipped
make figures                # rebuilds plots/teaser_fulltest.* from results/ (no GPU)
```

Nothing else runs without a GPU and the staged models; everything after this section is for a GPU
machine, and RUNBOOK.md walks through it on Runpod.

The Python package is `kvroute/`; its name dates from the routing goal. On a GPU pod use
`setup_cluster.sh`, which installs the pinned set in `pod-constraints.txt` (see RUNBOOK.md §1).

## Benchmarks and splits

Three conversational QA benchmarks over a shared document. Each turn depends on the history, and
each annotates the evidence its answer uses:

| benchmark | document | score | evidence annotation | adapter |
|---|---|---|---|---|
| ConvFinQA | financial report: text + table | exact numeric answer (strict) | `gold_inds` (sentences, table rows) | `kvroute/bench/convfinqa.py` |
| CoQA | passage | token F1 | rationale span | `kvroute/bench/convqa.py` |
| QuAC | passage | token F1 | answer span | `kvroute/bench/convqa.py` |

**Stage the data.** Run this on a machine with internet; GPU pods then run offline:

```sh
HF_TOKEN=... HF_HOME=<cache> bash stage_models.sh   # STAGE_70B=0 skips the 70B
```

It downloads the 3B and 8B, CoQA and QuAC (parquet), ConvFinQA (pinned commit, checked by sha256),
the UltraChat calibration texts for the translator, and the two encoders the cross-encoder ranker
uses. Everything lands in `kvroute/data/` (gitignored), and `python -m kvroute.check_staged` reads
every model file back.

**Splits are fixed and committed.** `splits/{convfinqa,coqa,quac}.json` hold the conversation ids
of a 60/20/20 train/dev/test split:
- Splits are by conversation, never by turn.
- They are stratified by task type and conversation depth, at seed 0.
- Generate them with `python -m kvroute.bench.splits --benchmarks coqa,quac` (add `--write` to
  write), from `configs/splits.yaml`.
- The lists must not change. `splits/README.md` has the counts and history.

How each split is used:
- **train** fits every ranker;
- **dev** chooses the selectors and settings;
- **test** is read once.

## The selectors

Every selector rebuilds a budget of the history: 20% of its tokens in the main results. All
selected positions and the prompt are rebuilt in one forward pass of the 8B, and the rest of the
cache stays translated. Each selector is a `recompute_<name>` condition, run by
`kvroute/labels/run.py` from a config's `conditions:` list. Its own compute is timed inside the
time to first token (`timing.include_selector: true`).

| selector | condition | code | how to build it |
|---|---|---|---|
| **Recency** (baseline) | `recompute_tail` | `labels/run.py` | nothing to fit |
| **RaReCache** (baseline, reimplemented from Sarkar et al. 2026, no code released) | `recompute_rare` | `translate/rare.py` | `python -m kvroute.translate.rare --config <labels config>`; `--check` prints its fidelity against the paper |
| **BM25** | `recompute_retrieved` | `predict/evidence.py` | nothing to fit |
| **Evidence ranker** (gradient-boosted trees over document units) | `recompute_predicted` | `predict/evidence_model.py` | `python -m kvroute.predict.evidence_model fit` (train; CPU, minutes); `eval --split dev` |
| **Cross-encoder ranker** (MiniLM fine-tuned on the annotations, inside the trees) | `recompute_xenc` | `predict/xenc_ranker.py` | `python -m kvroute.predict.xenc_ranker fit` (GPU or MPS, ~1 h) |
| **The 3B's attention** | `recompute_attn` | `predict/evidence_3b.py`, `predict/attn_ranker.py` | `python -m kvroute.predict.evidence_3b extract --split train` (GPU), then `python -m kvroute.predict.attn_ranker fit` |
| **split25**: every special token, then 25% of the rest on recency, the rest by the trees | `recompute_split25` | `labels/run.py` (`split_spans`) | uses the evidence ranker |
| **Small and precise**: special tokens + last 64 tokens + the ranker's top 2 units | `recompute_precisetrees`, `recompute_precisexenc` | `labels/run.py` | uses the trees or the cross-encoder ranker |
| **Annotated evidence** (the ceiling, not deployable) | `recompute_evidence` | `bench/*` (`conv.meta["evidence"]`) | nothing to fit |

**The translator under all of them** is `translate/ridge.py`: a closed-form ridge map per target
layer and head, with RoPE handled exactly, calibrated on chat-formatted UltraChat. Fit it with
`python -m kvroute.translate.fit --config translate_fit_primary` (RUNBOOK.md §5).

**To fit every ranker at once and pack them** with a checksummed manifest for the pods:

```sh
bash fit_fulldev_models.sh      # -> fulldev_models.tgz
```

## Running on Runpod

Two drivers, both described step by step in [RUNBOOK.md](RUNBOOK.md):
- **One A40 pod, a sample of conversations:** `STUDY=<study> bash runpod_rebuild.sh`. It fits
  whatever the study needs, runs a dev smoke test, labels, and writes the report.
- **Eight A40 pods, all of a split:** `fulldev_stage.sh` → `fulldev_deploy.sh` (one per pod,
  running `runpod_fulldev.sh`) → `fulldev_poll.sh`. This made the full-dev and full-test results.

A study is a pair of configs, `configs/labels_<study>_{convfinqa,convqa}.yaml`. Every run writes
one JSONL turn record per conversation × turn × condition (`kvroute/schema.py::TurnRecord`), with
its git sha and config hash. Turn the records into a report with:

```sh
python -m kvroute.labels.rebuild '<records>/labels_<study>_*.src*.jsonl' --out results/<study>_<date> \
  --compare recompute_tail:recompute_split25     # paired by turn, 95% CI over conversations
```

## Results

The run of record is every test conversation at 20%: `results/fulltest_2026-12-06.*`. It is
summarised in the figure below (`python -m kvroute.figures.f7_teaser`) and explained in RESULTS.md,
"The dev winners on all of test".
- **Against recency:** small and precise with the cross-encoder beats it on all three benchmarks
  (+1.9 / +1.5 / +2.1 points, ConvFinQA / CoQA / QuAC).
- **Against RaReCache:** every one of our selectors beats it, by 1.4–7.4 points.
- **Against a full re-read:** the best selector comes within 0.2–0.9 points of cold's accuracy, at
  0.71–0.88× its time to first token.

![accuracy loss vs time to first token, every test conversation](plots/teaser_fulltest.png)

## Repository layout

```
kvroute/            the package: bench/ (adapters), translate/ (ridge, RaReCache), labels/ (run.py
                    and reports), predict/ (the rankers), figures/
configs/            one YAML per study; configs/README.md maps each to its result
splits/             committed train/dev/test conversation ids
results/, plots/    committed reports and figures of the main runs
tests/              CPU tests (make test)
*.sh                pod setup (setup_cluster.sh, stage_models.sh) and the drivers above
archive/            the router and the preliminary experiments (archive/README.md)
third_party_kvtransfer/   vendored RoPE and cache helpers (commit 0d39a44)
```
