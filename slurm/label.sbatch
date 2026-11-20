#!/usr/bin/env bash
# Labelling pass as an array job: one shard per task, one JSONL per shard, no write contention.
#   sbatch slurm/label.sbatch labels_primary_convqa src
#   sbatch slurm/label.sbatch labels_primary_convqa tgt
#   sbatch slurm/label.sbatch labels_secondary src --limit 20     # anything after the rollout -> run.py
#
# The default is labels_primary_convqa, not labels_primary: labels_primary lists scienceworld and
# tau2, whose adapters still raise NotImplementedError, so every task would die on its first line.
#
# --translator-offload is added automatically when the translator would not fit beside the models:
# on a GPU under 40 GiB, and for every pair involving the 70B (whose maps are ~5 GiB fp32 next to
# ~86 GB of models on an H200). Offload is exact but adds the host->GPU copy to translate_ms, and
# RunMeta says so. Force it either way with OFFLOAD=1 / OFFLOAD=0.
#
# --requeue plus run.py's skip-existing resume means a task killed at the wall clock picks up
# where it stopped. That is the whole reason this is safe to run inside a time limit.
#SBATCH --job-name=kvr-label
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm/logs/label-%A_%a.out
#SBATCH --error=slurm/logs/label-%A_%a.out
set -euo pipefail
source slurm/env.sh
CONFIG="${1:-labels_primary_convqa}"
ROLLOUT="${2:-src}"
EXTRA=("${@:3}")
N=$(( ${SLURM_ARRAY_TASK_COUNT:-1} ))

if [[ -z "${OFFLOAD:-}" ]]; then
  gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  if [[ "$CONFIG" == *secondary* ]] || (( gpu_mib < 40 * 1024 )); then OFFLOAD=1; else OFFLOAD=0; fi
fi
[[ "$OFFLOAD" == 1 ]] && EXTRA+=(--translator-offload)
echo "[label] $CONFIG rollout=$ROLLOUT shard=${SLURM_ARRAY_TASK_ID:-0}/$N offload=$OFFLOAD extra=${EXTRA[*]:-}"

python -m kvroute.labels.run \
    --config "$CONFIG" \
    --rollout "$ROLLOUT" \
    --shard "${SLURM_ARRAY_TASK_ID:-0}/$N" \
    ${EXTRA[@]+"${EXTRA[@]}"}
