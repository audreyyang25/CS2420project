# archive

Work that is not the paper's main question, kept so it can still be read and reproduced. Set
aside on 2026-12-05, when every branch was merged into `main`. Nothing here is linted, but the
code these outputs came from is still in `kvroute/` and still tested; only the outputs, runbooks
and plotting scripts moved. Configs stay in `configs/` (see `configs/README.md`).

The main question, **which part of a translated cache to recompute**, keeps its latest runs at
the top level: `results/fulldev_2026-12-04.*` (every selector, all of dev), `results/test05_*` /
`results/test20_*` (test split), `results/rebuild_2026-11-30.*` and `plots/f5_rebuild.*` (how much
and which part).

## `router/`: the per-turn router (through 2026-11-29)

Which model answers each turn, and how the history reaches it (warm, resume, cold, translated,
hybrid). Its own code moved here on 2026-12-10: `code/route/` (was `kvroute/route/`),
`code/f4_frontier.py` (was `kvroute/figures/`), `tests/test_{route,live}.py`, `configs/route_*.yaml`,
`third_party_mtrouter/` (MTRouter, vendored at `ee9e457`) and the drivers `scripts/runpod_{all,queue,gap_probe}.sh`.
It no longer imports from here: to run it, `git checkout archive/router-in-package`, the last commit
with it inside the package. Shared code it also used stays in `kvroute/`
(`predict/{features,train}.py`, `labels/{safety,gap,gap_probe,validate}.py`, `figures/f1_handoffs.py`).

| what | files |
|---|---|
| safety predictor and router simulation at the 20-conversation checkpoint | `results/predictor_*.csv`, `results/route_sim_ckpt20.csv`, `plots/predictor_*`, `plots/router_choices*`, `plots/paper_router_ckpt20.*`, `plots/f4_frontier_ckpt20.png` |
| ConvFinQA 3B → 8B capability gap | `results/convfinqa_gap_*` |
| live router runbook (never run on a GPU) | `RUNBOOK_live_router.md` |

RESULTS.md: "Safety predictor…", "Router simulation…", "ConvFinQA: is there a 3B → 8B gap…".

## `preliminary/`: feasibility work and the first selector studies

| what | files |
|---|---|
| exp1–3 (from 2026-10-27): TTFT cost of switching, prefill caused by switches, KV translation quality, tail probe | `experiments/` (code, frozen), `results/exp*`, `results/logs/`, `plots/exp*`, `plots/table_*`, `plots/slide_findings/`, `plots/heo_compare.*` |
| selector studies on 30–60 dev conversations (2026-12-01/02), superseded by `fulldev` | `results/{evidence,retrieved,rare20,rare20_onepass,split20,attn05,attn20}_*`, `results/headroom_*`, `results/pointer_*`, `results/selector_router_*` |
| offline evidence rankers (BM25, trees, dense / cross-encoder, 3B attention) | `results/evidence_{retrieval,model,neural,3b}_dev*` |
| 12-02 headline figure (from the 20% and one-pass runs) | `results/headline_2026-12-02*` (`python -m kvroute.figures.f6_headline`) |
| attention-selector runbook | `RUNBOOK_phase1_attn.md` |
| exp1–3's shared helpers and pod setup (run from the project root) | `common.py`, `setup_pod.sh` |

Every command that regenerates these is in RESULTS.md's *Reproduce* table, with the paths here.
Turn records are not in git: RESULTS.md names whose laptop or volume holds each run's records.

## `PLAN_final_report.md`

The 2026-12-03 report plan, router included; superseded on 2026-12-05 by a task list that was itself removed on 2026-12-10 (see git history).

## Branches

Every branch was merged into `main` on 2026-12-05 and deleted. RESULTS.md still names
the branch each run was made on; its last commit is kept as the tag `archive/<branch>`:
`git checkout archive/convfinqa-pilot`. `convfinqa-pilot` was not merged: `convfinqa-strict`
superseded it, but its own ConvFinQA adapter and `runpod_pilot.sh` produced the own-history gap
result, so the tag is the only place that code lives.
