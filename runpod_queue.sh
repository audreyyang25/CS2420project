#!/usr/bin/env bash
# Everything Part A does for a set of model pairs, as ONE resumable queue on a dedicated GPU pod:
# load check -> translator fit -> sanity test -> labels (src + tgt rollouts) per split.
#
# On a DEDICATED card with no translator offload, the labels' ttft_ms / prefill_ms / translate_ms
# are real measurements, so this one pass produces quality labels AND timings together.
#
#   PAIRS=secondary SPLITS=test bash runpod_queue.sh        # first priority; needs an H200
#   PAIRS="secondary secondary_down" bash runpod_queue.sh   # H200 (70B FP8 ~70 GB + 8B ~16 GB)
#   PAIRS="primary primary_down"     bash runpod_queue.sh   # H100 80 GB is enough
#   LIMIT=10 SPLITS=test PAIRS=secondary bash runpod_queue.sh   # smaller
#
# The priority and the go/no-go rule for the 70B are in CLAUDE.md > "What to run next".
#
# Two pods can run the two lines above in parallel: they share no files.
#
# Knobs (environment):
#   PAIRS    which pairs, in order               default "secondary secondary_down primary primary_down"
#   SPLITS   which splits to label, in order     default "test dev" (train already has the pilot)
#   LIMIT    conversations per benchmark/split   default 20
#   OFFLOAD  1 = --translator-offload            default 0. Exact, but it adds a host->GPU copy to
#            translate_ms, so set it ONLY if a pair OOMs, and say so wherever its timings appear.
#   BENCH    label one benchmark's configs, labels_<pair>_<BENCH>.yaml       default: none, which
#            keeps the CoQA/QuAC configs (labels_primary_convqa, labels_<pair>). For ConvFinQA:
#              BENCH=convfinqa PAIRS="primary primary_down" SPLITS="train test dev" bash runpod_queue.sh
#   STOP_POD 1 = stop this pod when the queue exits, finished or failed   default 1 on Runpod.
#            Stopping releases the GPU and keeps /workspace (records, translators, models), so a
#            rerun resumes. 2026-11-28: cpu_tests failed 3 minutes in and the pod then sat idle at
#            the H200 rate for 8 hours, until the prepaid balance ran out. STOP_POD=0 to keep it up.
#
# RESUMABLE: a fitted translator is not refitted, and labels skip records already on disk, so
# rerun the same command after a crash or a pod restart. Records already on disk are SKIPPED, so
# do not copy earlier records into kvroute/data/records/ if you want this pod's timings for those
# turns: keep them in another folder. Progress: `tail -f logs/runpod_queue.log`; each step's full output is in
# logs/rq_<step>.log.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee -a logs/runpod_queue.log) 2>&1

PAIRS="${PAIRS:-secondary secondary_down primary primary_down}"
SPLITS="${SPLITS:-test dev}"
LIMIT="${LIMIT:-20}"
OFFLOAD="${OFFLOAD:-0}"
BENCH="${BENCH:-}"
STOP_POD="${STOP_POD:-$([[ -n "${RUNPOD_POD_ID:-}" ]] && echo 1 || echo 0)}"
CALIB=kvroute/data/calib/ultrachat_train_sft_chat.jsonl
export HF_HUB_OFFLINE=1
EXTRA=()
[[ "$OFFLOAD" == 1 ]] && EXTRA+=(--translator-offload)

step() {
  local name=$1; shift
  echo "[rq] $(date '+%F %T')  start  $name"
  if "$@" >"logs/rq_$name.log" 2>&1; then
    echo "[rq] $(date '+%F %T')  done   $name"
  else
    local rc=$?
    echo "[rq] $(date '+%F %T')  FAILED $name (exit $rc) -- see logs/rq_$name.log"
    return "$rc"
  fi
}

stop_pod() {  # on any exit: the queue is unattended overnight, and an idle GPU still bills
  [[ "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" ]] || return 0
  echo "[rq] $(date '+%F %T')  stopping pod $RUNPOD_POD_ID (STOP_POD=1; /workspace is kept)"
  sync
  runpodctl pod stop "$RUNPOD_POD_ID" 2>/dev/null ||        # runpodctl v3
    runpodctl stop pod "$RUNPOD_POD_ID" 2>/dev/null ||      # runpodctl v1
    { [[ -n "${RUNPOD_API_KEY:-}" ]] &&
      curl -fsS -X POST "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" \
        -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
        -d '{"action":"stop"}' >/dev/null; } ||
    echo "[rq] WARNING: could not stop the pod -- it is still billing; stop it from the console"
}
trap stop_pod EXIT

labels_config() {  # the primary pair's all-benchmark config waits for adapters; use its convqa twin
  if [[ -n "$BENCH" ]]; then echo "labels_$1_$BENCH"; return; fi
  if [[ $1 == primary ]]; then echo labels_primary_convqa; else echo "labels_$1"; fi
}

load_check() {  # minutes, not hours: both models load (FP8 included) and a few turns run
  python -m kvroute.labels.run --config "$(labels_config "$1")" --dry-run \
    --jsonl tests/fixtures/dryrun_conversations.jsonl --rollout tgt --conditions cold,warm
}

fit() {
  local ckpt="kvroute/data/translators/${1}_ridge_k8"
  if [[ -f "$ckpt/ridge.safetensors" ]]; then
    echo "$ckpt already fitted -- not refitting (move it aside to refit)"
    return 0
  fi
  python -m kvroute.translate.fit --config "translate_fit_$1" --texts-jsonl "$CALIB" --estimate-only &&
    python -m kvroute.translate.fit --config "translate_fit_$1" --texts-jsonl "$CALIB"
}

sanity() { KVROUTE_SANITY_PAIR=$1 python -m pytest tests/test_ridge_sanity.py -m gpu -s; }

label() {  # pair split rollout
  python -m kvroute.labels.run --config "$(labels_config "$1")" --rollout "$3" --split "$2" \
    --limit "$LIMIT" ${EXTRA[@]+"${EXTRA[@]}"}
}

echo "[rq] $(date '+%F %T')  begin  sha=$(git rev-parse --short HEAD) PAIRS='$PAIRS' SPLITS='$SPLITS' LIMIT=$LIMIT OFFLOAD=$OFFLOAD STOP_POD=$STOP_POD BENCH=${BENCH:-convqa}"
[[ -n "$(git status --porcelain --untracked-files=no)" ]] &&
  echo "[rq] WARNING: working tree is dirty; every record will say git_dirty: true"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

# transformers 5 on the pod vs 4.x on the Mac: the CPU suite catches that class of break in seconds
step cpu_tests env CUDA_VISIBLE_DEVICES="" python -m pytest -q || {
  echo "[rq] CPU tests fail on this environment -- fix that first; nothing else was run"
  exit 1
}

for pair in $PAIRS; do
  if ! step "${pair}_load" load_check "$pair"; then
    echo "[rq] $pair: models do not load/run -- skipping the pair"; continue
  fi
  if ! { step "${pair}_fit" fit "$pair" && step "${pair}_sanity" sanity "$pair"; }; then
    echo "[rq] $pair: translator not usable -- skipping its labels"; continue
  fi
  for split in $SPLITS; do
    for r in src tgt; do
      step "${pair}_${split}_${r}" label "$pair" "$split" "$r"
    done
  done
done

echo "[rq] $(date '+%F %T')  end"
