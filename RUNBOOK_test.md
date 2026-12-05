# Runbook: the final numbers on the test split (test05, then test20)

Written 2026-12-02 (Audrey). Based on `archive/preliminary/RUNBOOK_phase1_attn.md` (Katherine's), which worked as written.

Every deployable selector on **test**, at 5% and then 20% of the history, rebuilt in one pass, with each
selector's own compute inside the time to first token (`timing.include_selector: true`):

| study | conditions | configs |
|---|---|---|
| `test05` | cold, translated, recency (`tail`), trees (`predicted`), RaReCache (`rare`), 3B attention (`attn`), annotated evidence (the ceiling) | `labels_test05_{convfinqa,convqa}` |
| `test20` | the same, with `split25` (Ben's #8) in place of the evidence | `labels_test20_{convfinqa,convqa}` |

60 ConvFinQA, 30 CoQA and 30 QuAC **test** conversations (`LIMIT_CFQ` / `LIMIT_CQA`), 3B → 8B, src rollout.
Settings are dev's, unchanged. **Run each study once, and change no selector after reading its
records**: that is what makes these test numbers.

Rough time on an A40: ~1.5 h setup and fits (the trees, the 3B's train features and the attn ranker,
RaReCache's basis), then ~3 h per study. One night.

## 1. On the laptop: pack what the pod needs

The branch and the 3B → 8B translator (2 GB, not in git):

```sh
cd /Users/audreyyang/CS2420project
git bundle create /tmp/evidence-recompute.bundle evidence-recompute
tar -cf /tmp/test_pod.tar -C /tmp evidence-recompute.bundle \
    -C /Users/audreyyang/CS2420project/kvroute/data translators/primary_ridge_k8
```

## 2. Create the pod

Runpod console: **A40, Secure Cloud** (48 GB), the official **Runpod PyTorch** template, **container
disk 60 GB**, **volume 60 GB** (the calibration texts for RaReCache's basis need room). Open the web
terminal, then `tmux new -s run`.

## 3. Get the files onto the pod

Laptop: `runpodctl send /tmp/test_pod.tar`. Pod:

```sh
cd /workspace && runpodctl receive <code> && tar -xf test_pod.tar
```

## 4. Set up (pod, inside tmux)

```sh
cd /root && git clone -b evidence-recompute /workspace/evidence-recompute.bundle CS2420project && cd CS2420project
git log --oneline -1                     # the branch head
HF_HOME=/workspace/hf KVROUTE_ENV=/root/venv bash setup_cluster.sh
source /root/venv/bin/activate
read -s HF_TOKEN && export HF_TOKEN       # paste with Ctrl+Shift+V; nothing shows
HF_HOME=/workspace/hf STAGE_70B=0 STAGE_CALIB=1 bash stage_models.sh   # CALIB=1: RaReCache's basis
mkdir -p /workspace/results/{logs,recompute,predict,evidence_3b}
ln -s /workspace/results/logs logs
ln -s /workspace/results/recompute kvroute/data/recompute
ln -s /workspace/results/predict kvroute/data/predict
ln -s /workspace/results/evidence_3b kvroute/data/evidence_3b
echo logs >> .git/info/exclude && git status --porcelain   # must print nothing: a stray file would mark every record git_dirty
mkdir -p kvroute/data/translators && cp -r /workspace/translators/primary_ridge_k8 kvroute/data/translators/
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
```

## 5. Run (pod, inside tmux)

```sh
STOP_POD=0 HOLD_MIN=0 STUDY=test05 bash runpod_rebuild.sh; STOP_POD=1 HOLD_MIN=60 MAX_HOURS=8 STUDY=test20 bash runpod_rebuild.sh
```

- `;`, not `&&`, so a failed step in test05 cannot keep test20 from running.
- test20 stops the pod 60 minutes after it ends (time to copy results; a stop keeps `/workspace`), or
  at 8 hours into test20.
- Per study, `runpod_rebuild.sh` runs: preflight, the CPU suite, whatever is missing of RaReCache's
  basis, the trees and the attn ranker (fitted once, in test05), a 5-conversation **dev** smoke run
  (test is touched only by the real run), labelling on **test**, the report.
- The log's `begin` line must say `SPLIT=test`.
- Progress: `tail -f logs/runpod_rebuild.log` in a second tmux window (Ctrl+B, C). Each step's output
  is in `logs/rb_<step>.log`. If interrupted, rerun the same command: everything resumes.

## 6. Bring results back, then terminate the pod

Pod:

```sh
cd /workspace/results && tar -cf test_results.tar recompute logs; runpodctl send test_results.tar
```

Laptop: `runpodctl receive <code>`, into `kvroute/data/test_runpod_<date>/`. The reports are
`recompute/test05.{csv,json}` and `recompute/test20.{csv,json}`; copy them to `results/` with the date.
After both studies are back: **Terminate** the pod (not Stop).
