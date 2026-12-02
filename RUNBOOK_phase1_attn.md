# Runbook: Phase 1 of the 3B-probe GPU test (attn05, then attn20)

Written 2026-12-02 (Katherine). Spec: `docs/superpowers/specs/2026-12-02-attn-selector-gpu-design.md`
(Phase 1 section); plan: `docs/superpowers/plans/2026-12-02-attn-selector-phase1.md`.

Runs `recompute_attn` (the 3B probe) against recency, Audrey's trees and translation alone, at 5% of the
history (with the annotated evidence as the ceiling), then at 20%: 60 ConvFinQA, 30 CoQA and 30 QuAC dev
conversations each. Rough time on an A40: ~1 h setup, then ~2.6 h (attn05) and ~2.2 h (attn20).

## 1. On the laptop: pack what the pod needs

The pod needs the branch and the 3B -> 8B translator (2 GB, not in git):

```sh
cd /Users/katherine/CS2420project-3bprobe
git bundle create /tmp/evidence-3b-probe.bundle evidence-3b-probe
tar -cf /tmp/phase1_pod.tar -C /tmp evidence-3b-probe.bundle \
    -C /Users/katherine/CS2420project/kvroute/data translators/primary_ridge_k8
```

## 2. Create the pod

Runpod console: **A40, Secure Cloud**, the official **Runpod PyTorch** template, **container disk 60 GB**,
**volume 40 GB**. Open the web terminal (or SSH), then `tmux new -s run`.

## 3. Get the files onto the pod

Laptop: `runpodctl send /tmp/phase1_pod.tar` (copy the whole code). Pod:

```sh
cd /workspace && runpodctl receive <code> && tar -xf phase1_pod.tar
```

## 4. Set up (pod, inside tmux)

```sh
cd /root && git clone -b evidence-3b-probe /workspace/evidence-3b-probe.bundle CS2420project && cd CS2420project
git log --oneline -1                     # the branch head
HF_HOME=/workspace/hf KVROUTE_ENV=/root/venv bash setup_cluster.sh
source /root/venv/bin/activate
read -s HF_TOKEN && export HF_TOKEN       # paste with Ctrl+Shift+V; nothing shows
HF_HOME=/workspace/hf STAGE_70B=0 STAGE_CALIB=0 bash stage_models.sh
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
STOP_POD=0 HOLD_MIN=0 STUDY=attn05 bash runpod_rebuild.sh; STOP_POD=1 HOLD_MIN=60 MAX_HOURS=7 STUDY=attn20 bash runpod_rebuild.sh
```

`;` (not `&&`) so a failed step in attn05 cannot keep attn20 from running. attn20 stops the pod itself 60 minutes after it ends (time to copy results; a stop keeps `/workspace`), or at 7 hours. `runpod_rebuild.sh` runs, per study: preflight, the CPU suite, the evidence model and the attn ranker
(fitted once: 3B train features ~4 min, then the fits), a 5-conversation smoke run (it stops the study if `recompute_attn` recorded nothing), labelling, the report.
Progress: `tail -f logs/runpod_rebuild.log` in a second tmux window (Ctrl+B, C). Each step's output is in
`logs/rb_<step>.log`. If interrupted, rerun the same command: everything resumes.

## 6. Bring results back after each study, then delete the pod

Pod:

```sh
cd /workspace/results && tar -cf attn_results.tar recompute logs evidence_3b/_runs.jsonl $(ls evidence_3b/*/*/_skipped.json 2>/dev/null); runpodctl send attn_results.tar
```

Laptop: `runpodctl receive <code>`. The reports are `recompute/attn05.{csv,json}` and `recompute/attn20.{csv,json}`.
After both studies are back: **Terminate** the pod (not Stop).
