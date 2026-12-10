# Runbook: running the selector studies on Runpod

How every result in `results/` was produced, and how to rerun it. One file in place of the
per-study runbooks (`RUNBOOK_test.md`, `RUNBOOK_sweep.md`, `RUNBOOK_fulltest.md`, in git
history before 2026-12-10). README.md says what the selectors are; this file says how to run them.

There are two ways to run a study:

| | one pod: `runpod_rebuild.sh` | eight pods: `fulldev_*.sh` + `runpod_fulldev.sh` |
|---|---|---|
| for | a sample of conversations (60 ConvFinQA, 30 CoQA, 30 QuAC by default) | every conversation of a split, sharded `--shard k/8` |
| fits models | on the pod, whatever is missing | no: unpacks a checksummed archive fitted beforehand |
| studies | `recompute`, `evidence`, `retrieved`, `rare20`, `rare20_onepass`, `split20`, `attn05/20`, `test05/20`, `sweep02/05/10/20` | `fulldev` (all of dev), `fulltest` (all of test) |
| time, A40 | 1–11 h per study | ~16 h on 8 A40s (~$78) |

Each study has two configs, `configs/labels_<STUDY>_{convfinqa,convqa}.yaml`, listing its conditions,
budget and split. `configs/README.md` maps every config to its result.

## Rules that make the numbers comparable

- **All timing pods are A40s** (Secure Cloud, dedicated). TTFTs from different GPU types do not
  compare; `runpod_fulldev.sh` refuses any other card. Timings are the median of 5 after 2 warm-ups.
- **Clean tree.** Every record carries `git_sha` and `git_dirty`; a dirty record is not a result.
  On a pod, `git status --porcelain` must print nothing before a run (add `logs` to
  `.git/info/exclude`).
- **Test is read once.** Dev chooses selectors and settings; a test study is run once and nothing
  is changed after reading it. Smoke runs always read dev.
- **Terminate pods** when done (a stopped pod's disk keeps billing), and delete network volumes.

## 0. On the Mac

```sh
pip install -e '.[dev]'
make test && make lint
```

You need:
- **The 3B → 8B translator** at `kvroute/data/translators/primary_ridge_k8` (2 GB, not in git). To
  refit it, see §5.
- **For the eight-pod runs, the model archive `fulldev_models.tgz`** at the repo root (§4).
- **An HF token** for an account that has accepted the Meta Llama licences.
- **For the eight-pod runs, an SSH key** whose public half is on your Runpod account (`SSH_KEY=` on
  every `fulldev_*.sh` command).

## 1. One pod: `runpod_rebuild.sh`

**Pack (Mac):**

```sh
git bundle create /tmp/main.bundle main
tar -cf /tmp/pod.tar -C /tmp main.bundle -C kvroute/data translators/primary_ridge_k8
```

**Create the pod** (Runpod console): A40, Secure Cloud, the official Runpod PyTorch template,
container disk 60 GB, volume 60 GB. Open the web terminal, then `tmux new -s run`.

**Transfer:** `runpodctl send /tmp/pod.tar` on the Mac. Then on the pod:

```sh
cd /workspace && runpodctl receive <code> && tar -xf pod.tar
```

**Set up (pod).** Code and venv go on `/root`, because `/workspace` refuses `chmod`. Models and
outputs go on `/workspace`, through links.

```sh
cd /root && git clone -b main /workspace/main.bundle CS2420project && cd CS2420project
HF_HOME=/workspace/hf KVROUTE_ENV=/root/venv bash setup_cluster.sh
source /root/venv/bin/activate
read -s HF_TOKEN && export HF_TOKEN        # paste with Ctrl+Shift+V; nothing shows
HF_HOME=/workspace/hf STAGE_70B=0 STAGE_CALIB=1 bash stage_models.sh   # models, benchmarks, calibration texts, encoders
mkdir -p /workspace/results/{logs,recompute,predict,evidence_3b}       # targets before links
ln -s /workspace/results/logs logs
ln -s /workspace/results/recompute kvroute/data/recompute
ln -s /workspace/results/predict kvroute/data/predict
ln -s /workspace/results/evidence_3b kvroute/data/evidence_3b
mkdir -p kvroute/data/translators && cp -r /workspace/translators/primary_ridge_k8 kvroute/data/translators/
echo logs >> .git/info/exclude && git status --porcelain     # must print nothing
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
```

Optionally, untar `fulldev_models.tgz` here and verify it, so the rankers match the full-dev run
row for row:

```sh
python -m kvroute.manifest verify kvroute/data/predict kvroute/data/predict/MANIFEST.json
```

**Run (pod, in tmux):**

```sh
STOP_POD=1 HOLD_MIN=60 MAX_HOURS=8 STUDY=<study> bash runpod_rebuild.sh
```

Several studies on one pod: chain them with `;`, not `&&`, and give only the last one `STOP_POD=1`.
For each study the script runs these steps:
1. A preflight: the translator, the data, every model file readable.
2. The CPU test suite.
3. Every fit the study needs and the pod lacks (§3).
4. A five-conversation **dev** smoke run, which must produce every condition.
5. Labelling (`LIMIT_CFQ` / `LIMIT_CQA` conversations).
6. The report, written to `kvroute/data/recompute/<study>.{csv,json}`.

Progress is in `tail -f logs/runpod_rebuild.log`, and each step's output in `logs/rb_<step>.log`.
Rerun the same command to resume: finished records are skipped. The pod stops itself `HOLD_MIN`
minutes after the run ends; `touch logs/KEEP_POD` keeps it up.

**Bring back, then terminate (pod):**

```sh
cd /workspace/results && tar -cf results.tar recompute logs; runpodctl send results.tar
```

On the Mac, `runpodctl receive <code>` into `kvroute/data/<study>_runpod_<date>/`. Copy the report
to `results/<study>_<date>.*` and commit it.

## 2. Eight pods: all of a split (`fulldev`, `fulltest`)

This is how `results/fulldev_2026-12-04.*` and `results/fulltest_2026-12-06.*` were made.

1. **Fit the models once, on the Mac** (§3), or reuse the archive from the full-dev run:

   ```sh
   bash fit_fulldev_models.sh                # -> fulldev_models.tgz, with a checksummed MANIFEST.json
   SKIP_ATTN=1 bash fit_fulldev_models.sh    # without the 3B-attention ranker (fulltest)
   ```

   scikit-learn pickles do not travel between versions, so fit in a venv that matches
   `pod-constraints.txt` (`PY=...`). Each pod checks the manifest.
2. **Pack:** `git bundle create /tmp/fulldev.bundle main`.
3. **Create the pods** (Runpod console):
   - one network volume of ~150 GB, in a data center with 8 A40s free;
   - 8 × A40 pods (Secure Cloud, PyTorch template, container disk 60 GB);
   - the volume mounted at `/workspace`, and `HF_TOKEN` set as an environment variable;
   - note each pod's SSH host and port. Pod k runs shard k.
4. **Stage the volume once, against pod 0:**

   ```sh
   STUDY=fulltest bash fulldev_stage.sh <host0> <port0>
   ```

   It uploads the translator, the bundle and the archive (hash-checked), and stages the models and
   benchmarks. It also fits RaReCache's basis per benchmark and prints its fidelity check; record
   those numbers for the paper.
5. **Deploy.** Start pod 0 with the smoke run, wait for `done smoke_convqa`, then start the rest:

   ```sh
   STUDY=fulltest bash fulldev_deploy.sh <host0> <port0> 0 smoke
   STUDY=fulltest bash fulldev_deploy.sh <hostk> <portk> k        # k = 1..7
   ```

6. **Watch (Mac).** This mirrors every shard to `~/<study>_results/shard<k>/` every 10 minutes and
   exits when all are done:

   ```sh
   STUDY=fulltest PODS="h0:p0 h1:p1 ... h7:p7" bash fulldev_poll.sh
   ```

   - Check a single shard: `SSH_KEY=... bash fulltest_check_shard.sh <host> <port> <k>`.
   - Redeploy a failed shard with `REDEPLOY=1 ... fulldev_deploy.sh <host> <port> <k>`; it resumes.
7. **Report (Mac).** Pair the conditions you want with `--compare a:b`:

   ```sh
   python -m kvroute.labels.rebuild ~/fulltest_results/shard*/recompute/labels_fulltest_*.src*.jsonl \
     --out results/fulltest_<date> \
     --compare recompute_tail:recompute_split25 --compare recompute_tail:recompute_precisexenc \
     --compare recompute_rare:recompute_split25 --compare recompute_tail:recompute_rare  # ...
   ```

   The full list of comparisons used is in RESULTS.md "The dev winners on all of test".
8. **Terminate** all 8 pods and delete the volume.

## 3. The fits each selector needs

`runpod_rebuild.sh` does these itself. Run them by hand for the eight-pod runs, or to inspect.

| selector (condition) | fit | where it runs |
|---|---|---|
| recency (`recompute_tail`), BM25 (`recompute_retrieved`), annotated evidence (`recompute_evidence`), decoy (`recompute_decoy`) | none | — |
| evidence ranker, the trees (`recompute_predicted`); `recompute_split<P>`; small and precise (`recompute_precisetrees`) | `python -m kvroute.predict.evidence_model fit` (train split); `... eval --split dev` scores coverage | CPU, minutes |
| cross-encoder (`recompute_xenc`, `recompute_precisexenc`) | `python -m kvroute.predict.xenc_ranker fit`: fine-tunes MiniLM on train part A, fits the trees on part B | GPU or Apple MPS, ~1 h |
| the 3B's attention (`recompute_attn`) | `python -m kvroute.predict.evidence_3b extract --split train`, then `python -m kvroute.predict.attn_ranker fit` | the extract needs the 3B on a GPU |
| RaReCache (`recompute_rare`) | `python -m kvroute.translate.rare --config labels_<study>_convfinqa`, then the same with `--check` for the fidelity check | GPU, minutes |

## 4. Studies and their results

| study | what | result |
|---|---|---|
| `recompute` | how much (`hybrid_N`) and which part (`recompute_S`) to rebuild, dev | `results/rebuild_2026-11-30.*`, `plots/f5_rebuild.*` |
| `evidence`, `retrieved`, `rare20`, `rare20_onepass`, `split20`, `attn05/20` | the first selector studies on 30–60 dev conversations | `archive/preliminary/results/` |
| `test05`, `test20` | every deployable selector on 120 test conversations, at 5% and 20% | `results/test05_2026-12-03.*`, `results/test20_2026-12-03.*` |
| `fulldev` | every selector on all of dev, 20% (chose the winners) | `results/fulldev_2026-12-04.*` |
| `fulltest` | the dev winners on all of test, 20% (**the run of record**) | `results/fulltest_2026-12-06.*`, `plots/teaser_fulltest.*` |
| `sweep02/05/10/20` | every selector at 2–20% of the history, dev | **not run**; read with `python -m kvroute.labels.budget` |

## 5. Refitting the 3B → 8B translator (only if lost)

```sh
python -m kvroute.translate.fit --config translate_fit_primary --estimate-only   # memory budget
python -m kvroute.translate.fit --config translate_fit_primary                    # --stats-device cpu on 24 GB
pytest tests/test_ridge_sanity.py -m gpu -s                                       # NLL and special-token KV error
```

The fit needs the chat-formatted calibration texts (`STAGE_CALIB=1`). The translator behind every
result was fitted on an H200 on 2026-11-23. A refit is a different translator, so rerun everything
that depends on it.
