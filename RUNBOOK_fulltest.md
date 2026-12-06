# Runbook: the dev winners on all of test (`STUDY=fulltest`)

Written 2026-12-05 (Audrey). It reuses Katherine's 8-pod full-dev pipeline (2026-12-04, RESULTS.md
"Every selector on all of dev"), which worked as written; the scripts now take `STUDY`.

**What runs.** Every test conversation (690 ConvFinQA, 1,411 CoQA, 2,313 QuAC), 3B → 8B, src rollout,
the same settings and fitted models as the dev run, so test checks what dev chose:

| condition | why |
|---|---|
| `cold`, `translated` | the ceiling and the cheap end |
| `recompute_tail` (recency) | the baseline to beat |
| `recompute_split25`, `recompute_precisetrees`, `recompute_precisexenc` | the dev winners |
| `recompute_predicted` (the trees) | our plain ranker |
| `recompute_rare` (RaReCache) | prior work, with the 2026-12-03 timing fix, and its basis calibrated **per benchmark on train**, as the paper calibrates on each task's training subset (`rare.calib: task`) |
| `recompute_evidence` | the annotated evidence: the ceiling for a question-aware selector |

Out, from the dev run: the 3B's attention and the cross-encoder at 20% (too slow live; small and
precise with the cross-encoder beats the cross-encoder at 20%). Configs `labels_fulltest_{convfinqa,convqa}`.

**Run it once, and change nothing after reading it.** That is what makes it test. test05/test20
(2026-12-03, 60/30/30 conversations) stay in RESULTS.md as the earlier small run.

**Time and cost.** The dev run took ~16.5 h on 8 A40s with 10 conditions; this has 9, without the two
slowest, so expect ~12–15 h, roughly $57–71 at $0.59 per Secure A40-hour (8 × $0.59 = $4.72/h, read 2026-12-05), plus the network volume and the 90-minute hold.

## 0. What you need on the Mac

- `main` at the commit that adds this runbook, clean tree, pushed.
- The 3B → 8B translator at `kvroute/data/translators/primary_ridge_k8` (you have it).
- **The model archive `fulldev_models.tgz` at the repo root.** Use Katherine's, from the 2026-12-04
  run: the same fitted trees and cross-encoder as dev, and fitted with library versions that match
  the pods (scikit-learn pickles do not travel across versions; `kvroute.manifest` checks). Ask her
  for it. Only if it is gone: `SKIP_ATTN=1 bash fit_fulldev_models.sh` in a venv matching
  `pod-constraints.txt` (`PY=...`), and say in the paper that test used a refit.
- An SSH key whose public half is on your Runpod account, at `~/.ssh/id_rsa` or named by `SSH_KEY=` on every command below (e.g. `SSH_KEY=~/.runpod/ssh/runpodctl-ssh-key`, the key runpodctl registers).
- `HF_TOKEN` (Meta Llama licence accepted) to set as a pod environment variable.

## 1. Pack (Mac)

```sh
cd /Users/audreyyang/CS2420project
git bundle create /tmp/fulldev.bundle main
ls -la fulldev_models.tgz /tmp/fulldev.bundle
```

## 2. Create the volume and 8 pods (Runpod console)

- One **network volume**, ~150 GB, in a data center with 8 A40s free (the dev run used CA-MTL-1).
- **8 × A40** pods (Secure Cloud), the official **Runpod PyTorch** template, **container disk 60 GB**,
  the volume mounted at **/workspace**, environment variable **`HF_TOKEN`**. All must be A40s, or the
  TTFTs do not compare (the shard script refuses any other card).
- Note each pod's SSH host and port (Connect → SSH over exposed TCP). Pod k runs shard k.

## 3. Stage the shared volume, once, against pod 0 (Mac)

```sh
STUDY=fulltest bash fulldev_stage.sh <host0> <port0>
```

It uploads the translator, the bundle and the archive (hash-checked), stages the 3B, the 8B and the
benchmarks on the volume, then **fits RaReCache's basis on pod 0's GPU** (one per benchmark, from its
train conversations, a few minutes) and runs RaReCache's fidelity check. Its last lines print the
layer agreement: the paper reports 0.87 between two layers and 0.86–0.97 per layer against the shared
set. Write both numbers down for the paper; the run goes ahead whatever they read. Rerun on failure.

## 4. Deploy (Mac): pod 0 with the smoke run first, then the rest

```sh
STUDY=fulltest bash fulldev_deploy.sh <host0> <port0> 0 smoke
```

Wait for pod 0's smoke to pass (`ssh` in and `tail -f /workspace/results/fulltest/shard0/logs/runpod_fulldev.log`:
`done smoke_convqa`, then `start convfinqa`). The smoke run reads **dev**, never test. Then:

```sh
STUDY=fulltest bash fulldev_deploy.sh <host1> <port1> 1
# ... through shard 7
```

## 5. Watch (Mac)

```sh
STUDY=fulltest PODS="h0:p0 h1:p1 h2:p2 h3:p3 h4:p4 h5:p5 h6:p6 h7:p7" bash fulldev_poll.sh
```

It mirrors every shard to `~/fulltest_results/shard<k>/` every 10 minutes and exits when all are done,
failed or lost. Each pod holds 90 minutes after its shard ends, then stops itself. A failed shard:
`REDEPLOY=1 STUDY=fulltest bash fulldev_deploy.sh <host> <port> <k>` (resume skips finished records).

## 6. Report (Mac)

```sh
R=~/fulltest_results
python -m kvroute.labels.rebuild "$R"/shard*/recompute/labels_fulltest_*.src*.jsonl --out results/fulltest_<date> \
  --compare recompute_tail:recompute_split25 --compare recompute_tail:recompute_precisetrees \
  --compare recompute_tail:recompute_precisexenc --compare recompute_tail:recompute_predicted \
  --compare recompute_rare:recompute_split25 --compare recompute_rare:recompute_precisetrees \
  --compare recompute_rare:recompute_precisexenc --compare recompute_rare:recompute_predicted \
  --compare recompute_tail:recompute_rare --compare recompute_precisexenc:recompute_evidence
```

Commit `results/fulltest_<date>.*`, keep the records (`~/fulltest_results/`) and the volume's
`/workspace/deploy/rare_fulltest.log`. Then **terminate** all 8 pods and delete the volume.
