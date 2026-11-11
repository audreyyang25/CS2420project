#!/usr/bin/env bash
# Labelling pass as an array job: one shard per task, one JSONL per shard, no write contention.
#   sbatch slurm/label.sbatch labels_primary src
#   sbatch slurm/label.sbatch labels_primary tgt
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
CONFIG="${1:-labels_primary}"
ROLLOUT="${2:-src}"
N=$(( ${SLURM_ARRAY_TASK_COUNT:-1} ))

python -m kvroute.labels.run \
    --config "$CONFIG" \
    --rollout "$ROLLOUT" \
    --shard "${SLURM_ARRAY_TASK_ID:-0}/$N"
