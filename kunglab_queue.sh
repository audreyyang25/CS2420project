#!/usr/bin/env bash
# Part A's remaining GPU work for the Nov 22 freeze, as ONE sequential queue on kunglab GPU 0.
# (GPU 1 is the labmate's: never point this at it.)
#
#   tmux new -s queue
#   source /mnt/sda/$USER/venv/bin/activate
#   bash kunglab_queue.sh                 # LIMIT=20 conversations per benchmark per split
#   LIMIT=10 bash kunglab_queue.sh        # smaller, if time runs short
#
# Everything is RESUMABLE: labels skip records already on disk and a finished fit is not redone,
# so after a crash or a reboot just run it again. Progress: `tail -f logs/queue.log`; each step's
# full output is in logs/queue_<step>.log (grep it for `[skip]` -- an OOM-skipped turn shows there).
#
# Order is by value to Parts B and C:
#   1. 3b -> 8b on TEST   F3 and F4 are on the test split, and no test records exist yet
#   2. 8b -> 3b fit       then its sanity test; a failing sanity test skips step 3, not step 4
#   3. 8b -> 3b on TEST   the second pair in F4
#   4. 3b -> 8b on DEV    for tuning the predictor; train already has the 40-per-benchmark pilot
# Each labelling step runs the src rollout then the tgt rollout.
#
# Timings from this machine are NOT results (shared GPU, translator offload); quality is.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee -a logs/queue.log) 2>&1

export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"  # the fit's CPU moments; leave cores for others
LIMIT="${LIMIT:-20}"
CALIB=kvroute/data/calib/ultrachat_train_sft_chat.jsonl
DOWN_CKPT=kvroute/data/translators/primary_down_ridge_k8

step() {
  local name=$1; shift
  echo "[queue] $(date '+%F %T')  start  $name"
  if "$@" >"logs/queue_$name.log" 2>&1; then
    echo "[queue] $(date '+%F %T')  done   $name"
  else
    local rc=$?
    echo "[queue] $(date '+%F %T')  FAILED $name (exit $rc) -- see logs/queue_$name.log"
    return "$rc"
  fi
}

label() {  # config split  -> src rollout, then tgt rollout
  local cfg=$1 split=$2 r
  for r in src tgt; do
    step "${cfg}_${split}_${r}" python -m kvroute.labels.run --config "$cfg" --rollout "$r" \
      --split "$split" --limit "$LIMIT" --translator-offload
  done
}

fit_down() {
  if [[ -f "$DOWN_CKPT/ridge.safetensors" ]]; then
    echo "[queue] $DOWN_CKPT already fitted -- skipping the fit (move it aside to refit)"
    return 0
  fi
  python -m kvroute.translate.fit --config translate_fit_primary_down --texts-jsonl "$CALIB" \
    --stats-device cpu --estimate-only &&
    python -m kvroute.translate.fit --config translate_fit_primary_down --texts-jsonl "$CALIB" \
      --stats-device cpu
}

sanity_down() {
  KVROUTE_SANITY_PAIR=primary_down python -m pytest tests/test_ridge_sanity.py -m gpu -s
}

git_state=$(git status --porcelain --untracked-files=no | grep -v 'kvroute/data/.gitkeep' || true)
[[ -n "$git_state" ]] && echo "[queue] WARNING: working tree is dirty; every record will say git_dirty: true"
echo "[queue] $(date '+%F %T')  begin  sha=$(git rev-parse --short HEAD) LIMIT=$LIMIT"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader -i 0

label labels_primary_convqa test

if step fit_primary_down fit_down && step sanity_primary_down sanity_down; then
  label labels_primary_down test
else
  echo "[queue] 8b -> 3b translator not usable -- skipping its labels; continuing with dev"
fi

label labels_primary_convqa dev

echo "[queue] $(date '+%F %T')  end"
