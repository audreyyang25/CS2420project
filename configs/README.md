# configs

One YAML per experiment. Every config stays in this folder, even for archived work, because the
runners build their paths from it (`runpod_rebuild.sh` reads `configs/labels_${STUDY}_*.yaml`,
`labels/run.py --config <name>`) and `tests/test_configs.py` loads every file here. Which line of
work each belongs to:

## Main question: which part of a translated 3B → 8B cache to recompute

| config | study | result |
|---|---|---|
| `base.yaml`, `splits.yaml`, `translate_fit_primary.yaml` | shared: defaults, the split, the 3B → 8B translator | — |
| `labels_recompute_{convfinqa,convqa}` | how much and which part to rebuild (2026-11-30) | `results/rebuild_2026-11-30.*`, `plots/f5_rebuild.*` |
| `labels_fulldev_{convfinqa,convqa}` | every selector on all of dev (2026-12-04) | `results/fulldev_2026-12-04.*` |
| `labels_test05_*`, `labels_test20_*` | deployable selectors on test at 5% / 20% (2026-12-03) | `results/test05_2026-12-03.*`, `results/test20_2026-12-03.*` |
| `labels_sweep{02,05,10,20}_*` | budget sweep (`RUNBOOK_sweep.md`) | **not run yet** |
| `labels_fulltest_{convfinqa,convqa}` | the dev winners on all of test, RaReCache calibrated per benchmark (2026-12-06, `RUNBOOK_fulltest.md`) | `results/fulltest_2026-12-06.*` |

## Preliminary selector studies (30–60 dev conversations; superseded by `fulldev`)

Results in `archive/preliminary/results/`.

| config | study |
|---|---|
| `labels_evidence_*` | annotated evidence vs. decoy vs. recency (2026-12-01) |
| `labels_retrieved_*` | BM25 vs. recency (2026-12-01) |
| `labels_rare_*`, `labels_rare20_*` | every selector at 20%, RaReCache (2026-12-01) |
| `labels_rare20_onepass_*` | one-pass rebuild timing (2026-12-02) |
| `labels_split20_*` | split budget and the per-turn selector router (2026-12-02) |
| `labels_attn05_*`, `labels_attn20_*`, `evidence_3b_probe.yaml` | the 3B's attention as a selector (2026-12-02) |

## Router (set aside 2026-12-05)

Results in `archive/router/`.

| config | what |
|---|---|
| `labels_primary*`, `labels_secondary*` | the router's turn records (3B ↔ 8B, 8B ↔ 70B, both directions) |
| `translate_fit_primary_down.yaml`, `translate_fit_secondary*.yaml` | translators the router needs besides 3B → 8B |
| `predict.yaml` | Part B, the safety predictor |
| `route_sim.yaml`, `route_mtrouter.yaml`, `route_live.yaml` | simulator, MTRouter baseline, live router |
| `gap_probe.yaml`, `gap_probe_convfinqa.yaml` | capability-gap probes |
