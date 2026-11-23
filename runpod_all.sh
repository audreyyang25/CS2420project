#!/usr/bin/env bash
# Everything one H200 pod can do, unattended, in priority order: Part A for all four pairs via
# runpod_queue.sh, then Part B (the safety predictor, CPU) whenever new labels have landed.
#
#   tmux new -s all
#   bash runpod_all.sh                      # resumable: rerun the same command after any crash
#   LIMIT_70B=10 bash runpod_all.sh         # if the 70B go/no-go says 20 will not fit in a day
#
# Phases (each one resumable, each one skipped steps already done):
#   1. 8b -> 70b on test                    the headline latency pair; never run before
#   2. 3b <-> 8b: train, then test + dev    train is what predict/ fits on -- runpod_queue.sh
#      + Part B                             labels test/dev only by default
#   3. 70b -> 8b on test
#   4. 8b <-> 70b: dev + train              so the secondary pairs get a predictor too
#      + Part B again
#
# The 70B go/no-go in CLAUDE.md still applies: an hour into phase 1's `secondary_test_src`, count
# finished conversations; if 40 will not finish within ~half a day, kill this, and rerun with
# LIMIT_70B=10 (records already written are kept).
#
# Before the first run, if they exist: copy the 3b <-> 8b translators into kvroute/data/translators/
# (no refit), and earlier shared-GPU records into kvroute/data/records_sharedgpu/ (Part B reads
# them; the pod re-times those turns instead of skipping them). Progress: logs/runpod_all.log.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee -a logs/runpod_all.log) 2>&1

LIMIT="${LIMIT:-20}"           # conversations per benchmark per split, test/dev
LIMIT_TRAIN="${LIMIT_TRAIN:-40}"  # train: the size of the earlier pilot
LIMIT_70B="${LIMIT_70B:-$LIMIT}"

say() { echo "[all] $(date '+%F %T')  $*"; }
queue() { say "runpod_queue: $*"; env "$@" bash runpod_queue.sh; }
predict() {
  say "Part B: predict/train.py"
  if python -m kvroute.predict.train --config predict >"logs/all_predict.log" 2>&1; then
    say "Part B done -- table in logs/all_predict.log, outputs in kvroute/data/predict/"
  else
    say "Part B FAILED (no labelled records yet?) -- see logs/all_predict.log; continuing"
  fi
}

say "begin  sha=$(git rev-parse --short HEAD) LIMIT=$LIMIT LIMIT_TRAIN=$LIMIT_TRAIN LIMIT_70B=$LIMIT_70B"

queue PAIRS=secondary SPLITS=test LIMIT="$LIMIT_70B"
queue PAIRS="primary primary_down" SPLITS=train LIMIT="$LIMIT_TRAIN"
queue PAIRS="primary primary_down" SPLITS="test dev" LIMIT="$LIMIT"
predict
queue PAIRS=secondary_down SPLITS=test LIMIT="$LIMIT_70B"
queue PAIRS="secondary secondary_down" SPLITS="dev train" LIMIT="$LIMIT_70B"
predict

say "end -- copy back kvroute/data/{records,translators,predict} and logs/, then TERMINATE the pod"
