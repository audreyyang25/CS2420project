# Selectors on the full dev split: design (2026-12-03)

Branch `fulldev-selectors`. Decided with Katherine on 2026-12-03; every decision below records its
reason. Context: `archive/PLAN_final_report.md` (branch `plan-final-report`).

## Goal

Compare every selector of "what part of a translated 3B → 8B cache to recompute" on **all of dev**
(691 ConvFinQA, 1,421 CoQA, 2,314 QuAC conversations), so that the one or two selectors the paper
reports on test are chosen with narrow intervals. Earlier dev runs used 30–60 conversations per
benchmark, and no paired difference against recency was significant.

## Decisions

| # | decision | why |
|---|---|---|
| D1 | **One budget, 20%** (`selector.fraction: 0.2`) | every earlier selector result (rare20, split20, attn20) is at 20%, so the run compares directly; two budgets would cost ~65% more |
| D2 | **Conditions (10):** cold, translated, `recompute_evidence` (ceiling), `recompute_tail` (recency), `recompute_predicted` (Audrey's trees), `recompute_split25` (Ben), `recompute_attn` (Katherine), `recompute_xenc` (new), `recompute_precisexenc` (new), `recompute_precisetrees` (new) | every selector the team has built, plus the two references; `nohist` is left out (it adds a decode per turn and is not needed to choose a selector) |
| D3 | **`recompute_xenc` = Wency's #3, "fine-tuned cross-encoder inside the trees", run live** | the best offline ranker (coverage 0.840 / 0.759 / 0.418; top unit is evidence 0.88 / 0.76 / 0.40) and never yet run on the GPU |
| D4 | **The cross-encoder's query uses the 3B's own previous answer**, never the gold one; its time is inside TTFT | the two things this run measures and an offline lookup table could not: realistic inputs and serving cost |
| D5 | **New selector "small and precise", `recompute_precise<ranker>`:** the chat template's special tokens + the last 64 history tokens + the ranker's **top 2** units, no percentage budget | the evidence at 2–5% of the history beats every selector at 18%, so test precision over size; the recorded `rebuilt` share shows what it costs |
| D6 | **The ranker of "small and precise" is a setting**; run both, `recompute_precisexenc` and `recompute_precisetrees` (Audrey's trees, as `predicted`). Named with no `_` because `_` joins union parts in a condition name (`recompute_evidence_dialogue`); the ranker sits in the name like Ben's `split25` | xenc is the most precise ranker, the trees have no new dependency; both cost one condition (~12 A40-h, ~$5, ~1.5 h on 8 pods) and answer whether ranker quality matters at this size; if the xenc work slips, `precisetrees` still runs |
| D7 | **Fit every model once, on Katherine's laptop, and copy one archive to every pod** | fastest (no pod waits ~1 h on a fit; the 3B train features are already on the laptop) and quality is unchanged: the laptop's versions match `pod-constraints.txt` exactly (scikit-learn 1.9.1, torch 2.14.0, transformers 5.22.2, numpy 2.3.5), and every shard uses identical models. MPS vs CUDA can differ in the last digits of the fine-tune; that changes nothing about its quality, and no pod refits |
| D8 | **8 A40 pods, `--shard i/8`**, all A40 | ~125 A40-h → ~15–16 h wall-clock, ~$50. One GPU type, or TTFTs are not comparable |
| D9 | **Orchestrated from Katherine's Mac** (Claude deploys, watches, collects, reruns failed shards); each pod stops itself when done | as the 2026-12-02 overnight run, times 8; a dead shard is noticed and rerun the same night. The Mac must stay awake |
| D10 | **Branch `fulldev-selectors`, from `evidence-3b-probe`, merging `predictors-dense-xenc` and `split-router`; not merged into `main` yet** | the three selector families live on three branches; merging into `main` is the team's call after the run |
| D11 | **Full dev, not a sample** | ~5–7× narrower intervals than 30–60 conversations; affordable when sharded |

## 1. Branch and merge

- `fulldev-selectors` starts at `evidence-3b-probe` (`bb09a9f`: attention selector + Audrey's
  `evidence-recompute`).
- Merge `origin/predictors-dense-xenc` (Wency): only RESULTS.md conflicts; keep both sections.
- Merge `origin/split-router` (Ben): `kvroute/labels/run.py`, `runpod_rebuild.sh` and
  `tests/test_labels.py` conflict. Both sides added selector conditions to the same lists and
  functions; the resolution keeps both (`recompute_attn` and `recompute_split<P>` side by side).
- Gate: the full CPU suite (`python -m pytest -q`) passes after each merge, before new code.

## 2. The new selectors

### `recompute_xenc` (`kvroute/predict/xenc_ranker.py`, new)

Modelled on `predict/attn_ranker.py`; `predict/evidence_neural.py` stays the single definition of
the features and the fine-tune.
- **Fit** (`python -m kvroute.predict.xenc_ranker fit`): per benchmark, as Wency's #3: split train
  by `evidence_neural.part`; fine-tune the cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`,
  2 epochs, 8 negatives per turn, lr 2e-5) on part A; on part B compute the dense
  (`BAAI/bge-small-en-v1.5`) and fine-tuned cross-encoder features and fit the trees on Audrey's
  features + those groups (`evidence_neural`'s `trees_xft` columns: base, dense, xft). Same caps and seed as Wency's run. Writes one folder
  per benchmark: the fine-tuned model, and a pickle of the trees with their feature list and meta;
  and the dense encoder itself, saved into `dense/` beside the pickle, because the pods run offline
  and have no hub copy of it.
- **At switch time**, inside `build_target_cache` and so inside TTFT, timed as
  `features.selector_ms`:
  1. build the query (`evidence_neural.queries`) from the previous question, the history's own
     previous assistant message (the 3B's answer) and this question;
  2. score every unit with the fine-tuned cross-encoder (#3's trees read Audrey's features, the dense
     cosines and the fine-tuned scores, `evidence_neural`'s `trees_xft`; the zero-shot cross-encoder
     is not among them, so it is not loaded);
  3. embed the query with bge-small; the units' embeddings are computed once per conversation and
     reused (a server indexes the document once), and that first computation is recorded in
     `selection_total_ms`, never hidden;
  4. the trees rank the units; the top units are rebuilt up to the 20% budget.
- The two models (bge-small and the fine-tuned MiniLM, ~200 MB) load once per process onto the
  labelling GPU, at startup (`XencRanker.warm`, called by `labels/run.py` before any turn): a missing
  model stops the shard there, and no load or first CUDA kernel is charged to a timed turn.
- Refuses a benchmark it has no model for, or a model whose feature list differs (fail fast, as
  `AttnRanker`).

### `recompute_precisexenc` / `recompute_precisetrees` (in `labels/run.py`)

Rebuilds, in one pass: every special token of the chat template, the last 64 history tokens, and
the top 2 units of the ranker (`xenc`, or Audrey's trees as `predicted` uses them). No `selector.fraction`; the record's
`rebuilt` share says what it came to. Reuses Ben's split-selector code for the special-token and
recency parts. The two constants are config fields (`precise: {top_units: 2, recent_tokens: 64}`).

## 3. Fitting on the laptop, and the archive

One script, `fit_fulldev_models.sh` at the repo root (beside the `runpod_*.sh` scripts), on the laptop, from this branch,
clean tree:
- `python -m kvroute.predict.evidence_model fit` → `evidence_model.pkl` (`predicted`, `split25`,
  `precisetrees`);
- `python -m kvroute.predict.attn_ranker fit` → `attn_ranker.pkl` (from the 3B train features
  already in `kvroute/data/evidence_3b/train`, extracted 2026-12-02 at `3739036`);
- `python -m kvroute.predict.xenc_ranker fit` → `xenc/<benchmark>/`.

Packed as `fulldev_models.tgz` with `MANIFEST.json`: git sha, git dirty, library versions, and a
sha256 per file. Each pod verifies the manifest before its smoke run and refuses to label on a
mismatch, a missing file, or a model that fails to load.

## 4. The run

- Configs `labels_fulldev_convfinqa.yaml` and `labels_fulldev_convqa.yaml`: the 10 conditions of
  D2, `splits: [dev]`, no limit, `selector.fraction: 0.2`, `rebuild.single_pass: true`,
  `timing: {warmup: 2, repeats: 5, report: median, include_selector: true}`,
  `date_string: "26 Jul 2024"`, decode as the earlier studies (128 tokens ConvFinQA, 512 CoQA/QuAC),
  `out:` under `kvroute/data/recompute/`.
- Each of 8 A40 pods runs both configs with `--shard i/8`.
- Orchestration (from the Mac): create 8 A40 pods (console or `runpodctl`); copy the git bundle and
  `fulldev_models.tgz` to each; set up as `/root` (CLAUDE.md "Pods: code and venv on /root"); run
  the smoke check on pod 0 first (5 conversations, all 10 conditions, zero skips, every selector
  records `selector_ms`); then start all 8 shards. One watcher polls every pod; each shard's records
  are copied to the Mac when it finishes; a dead shard is rerun (resume skips finished records).
  Each pod stops itself at the end (`STOP_POD=1`); Katherine terminates them after collection.
- Estimate: ~125 A40-h, ~15–16 h on 8 pods, ~$50. Started Thursday evening, done Friday morning.
- After: concatenate the shards; `python -m kvroute.labels.rebuild` with paired comparisons of every
  selector against recency and against `recompute_xenc`; a RESULTS section; choose the test
  selectors.

## 5. Testing and failure handling

CPU tests (tiny models, no download):
- `xenc_ranker`: fit and rank on synthetic conversations; the query reads the history's own previous
  answer, never gold; a wrong-benchmark or wrong-feature model is refused.
- `recompute_precisexenc` / `recompute_precisetrees` select exactly the special tokens + the last 64 tokens + the top 2
  units, with either ranker, and needs no `selector.fraction`.
- The manifest check catches a missing or altered file.

On the GPU: the pod-0 smoke run before launch. A turn where a selector fails is a `[skip]` (as
`recompute_attn`); a model that does not load stops the shard at start; a dead pod is rerun.

## 6. What comes after (not part of this build)

1. **Friday morning, dev only:** choose the paper's one or two selectors, and whether "small and
   precise" beats 20%. The last decision made on any data.
2. **Friday night, one GPU run on test, used exactly once:**
   - the selector head-to-head (3B → 8B, src): cold, translated, evidence, recency, RaReCache and
     the chosen selector(s), on as much of test as the budget allows;
   - the router's labels on a subset of test **and** train (~150 + 150 per benchmark): both
     directions, both rollouts (`src` with the handoff menu, `tgt` with warm/resume), one GPU type,
     median-of-5 timings (this also replaces the router's single-shot H200 records).
3. **Thursday–Friday, laptop, in parallel with the GPU runs:** router code: the selective-recompute
   handoffs in `route/`, the budget, the budget-constrained policy, the frontier plot.
4. **Saturday:** refit Part B and the router's estimates on train, simulate on test, the headline
   figure (quality against budget and TTFT; `ours` vs `mtrouter_cold`, MTRouter's estimator,
   always small / large, oracle).
5. **Saturday–Tuesday:** write. Due Wednesday 2026-12-10.

Open before Friday night: the budget unit (token pricing with a cached discount, or GPU time), and
whether ConvFinQA joins the router set.
