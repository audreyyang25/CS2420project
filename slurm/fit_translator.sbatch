#!/usr/bin/env bash
# Fit the ridge translator. One GPU, one task.
#   sbatch slurm/fit_translator.sbatch translate_fit_primary
#   sbatch slurm/fit_translator.sbatch translate_fit_secondary --stats-device cpu   # extra args -> fit.py
#SBATCH --job-name=kvr-fit
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/fit-%j.out
#SBATCH --error=slurm/logs/fit-%j.out
set -euo pipefail
source slurm/env.sh
CONFIG="${1:-translate_fit_primary}"
CALIB=kvroute/data/calib/ultrachat_train_sft_chat.jsonl
EXTRA=("${@:2}")

# Free check first: an over-budget fit should die in seconds, not an hour in.
python -m kvroute.translate.fit --config "$CONFIG" --texts-jsonl "$CALIB" --estimate-only ${EXTRA[@]+"${EXTRA[@]}"}
python -m kvroute.translate.fit --config "$CONFIG" --texts-jsonl "$CALIB" ${EXTRA[@]+"${EXTRA[@]}"}
