# Runbook: the budget sweep on dev (sweep02 → sweep20)

Written 2026-12-03 (Audrey). Same pod recipe as `RUNBOOK_test.md`, which worked as written.

The question: **at how small a budget does each selector still match RaReCache at 20%?** A smaller
budget is less recompute and a lower time to first token. Every selector, at 2%, 5%, 10% and 20% of the
history, rebuilt in one pass, with each selector's own compute **inside** the time to first token
(`timing.include_selector: true`), so the comparison is fair:

| selector | condition | what its time covers |
|---|---|---|
| recency | `recompute_tail` | nothing to choose |
| trees (ours) | `recompute_predicted` | features + gradient boosting over the document's units |
| RaReCache | `recompute_rare` | its residual scores over the translated cache |
| 3B attention | `recompute_attn` | the 3B's attention features + the trees |
| cross-encoder (Wency's #3) | `recompute_xenc` | the query's bge-small embedding + the fine-tuned MiniLM cross-encoder over the units + the trees (see the note below) |

**Note (2026-12-05, merge into `integration`).** `recompute_xenc` now runs Katherine's
`kvroute/predict/xenc_ranker.py` (the one the full-dev run used, fitted to
`kvroute/data/predict/xenc/xenc_ranker.pkl`, `xenc_ranker.DEFAULT_PATH`; `python -m
kvroute.predict.xenc_ranker fit`), not the 2026-12-03 version this runbook was written for. That
ranker embeds a conversation's document units **once per conversation** (`prepare`, outside the
timed compute) and caches them; only the per-turn work (the query embedding, the cross-encoder, the
trees) is in `selector_ms`. So its time is **not** the upper bound described above: it is what a
server that embeds a document once would pay. Say so beside any sweep TTFT for `recompute_xenc`.
Two more consequences of the merge: bundle `main` (or `integration` until it lands), not
`evidence-recompute` (§1), and reuse the full-dev models rather than refitting (§1b), so the
sweep's 20% row is the same rankers as the full-dev numbers.

Plus `cold` and `translated` as references. 60 ConvFinQA, 30 CoQA and 30 QuAC **dev** conversations,
3B → 8B, src rollout; configs `labels_sweep{02,05,10,20}_{convfinqa,convqa}`. Dev, not test: test has
been read once already (`results/test{05,20}_2026-12-03.*`), and choosing a budget belongs on dev.

Rough time on an A40: ~2 h setup and fits (RaReCache's basis, the trees, the attn ranker, and the
cross-encoder fine-tune, new), then ~2–2.5 h per study. **~10–11 h, about $6–7.**

## 1. On the laptop: pack

```sh
cd /Users/audreyyang/CS2420project
git bundle create /tmp/main.bundle main      # `integration` until it is merged; NOT evidence-recompute
tar -cf /tmp/sweep_pod.tar -C /tmp main.bundle \
    -C /Users/audreyyang/CS2420project/kvroute/data translators/primary_ridge_k8
```

## 1b. Reuse the full-dev models (recommended)

`fulldev_models.tgz` (Katherine's laptop, or `/workspace/deploy/` on the `ill_green_firefly`
volume) holds the evidence model, the attn ranker and the cross-encoder ranker the full-dev run
used, with a checksummed `MANIFEST.json`. Untar it at the repo root on the pod and verify it:

```sh
tar xzf fulldev_models.tgz && python -m kvroute.manifest verify kvroute/data/predict kvroute/data/predict/MANIFEST.json
```

`runpod_rebuild.sh` then skips every fit whose output exists (the trees, the attn ranker, the
cross-encoder). Refitting on the pod instead gives a separate fit, not comparable row for row with
the full-dev run: say so if you do.

## 2–4. Pod, transfer, setup

As `RUNBOOK_test.md` §2–4 (A40 Secure Cloud, PyTorch template, container disk 60 GB, volume 60 GB;
`sweep_pod.tar` in place of `test_pod.tar`). `stage_models.sh` now also stages the two encoders
(`STAGE_ENCODERS=1` by default): `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2`.
Keep `STAGE_CALIB=1` for RaReCache's basis.

## 5. Run (pod, inside tmux)

```sh
STOP_POD=0 HOLD_MIN=0 STUDY=sweep02 bash runpod_rebuild.sh; STOP_POD=0 HOLD_MIN=0 STUDY=sweep05 bash runpod_rebuild.sh; STOP_POD=0 HOLD_MIN=0 STUDY=sweep10 bash runpod_rebuild.sh; STOP_POD=1 HOLD_MIN=60 MAX_HOURS=8 STUDY=sweep20 bash runpod_rebuild.sh
```

- sweep02 fits everything once (the cross-encoder fine-tune is the new step: `logs/rb_xenc_ranker.log`);
  the later studies reuse the fits.
- The smoke run must show a `recompute_xenc` record, or the study stops (it checks the record
  exists; check `features.selector_ms` on it yourself in the dryrun file).
- Progress: `tail -f logs/runpod_rebuild.log`. Rerun the same command to resume.

## 6. Bring results back, read them, terminate

Pod: `cd /workspace/results && tar -cf sweep_results.tar recompute logs; runpodctl send sweep_results.tar`.
Laptop: `runpodctl receive <code>` into `kvroute/data/sweep_runpod_<date>/`, then

```sh
R=kvroute/data/sweep_runpod_<date>/recompute
python -m kvroute.labels.budget \
  --study sweep02="$R/labels_sweep02_*.src.jsonl" --study sweep05="$R/labels_sweep05_*.src.jsonl" \
  --study sweep10="$R/labels_sweep10_*.src.jsonl" --study sweep20="$R/labels_sweep20_*.src.jsonl" \
  --compare recompute_rare@sweep20:recompute_predicted@sweep05 \
  --compare recompute_rare@sweep20:recompute_predicted@sweep10 \
  --compare recompute_rare@sweep20:recompute_xenc@sweep05 \
  --compare recompute_rare@sweep20:recompute_attn@sweep05 \
  --out results/budget_dev_<date>
```

Then **Terminate** the pod (not Stop).
