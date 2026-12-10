#!/usr/bin/env bash
# The capability-gap probe (kvroute/labels/gap_probe.py) on one pod, unattended: CPU suite, every
# model in the config (vLLM, one process each), the gap table, then the pod stops itself.
# Pod setup: CLAUDE.md > "Pods: code and venv on /root" (any gap-probe config; the default is ConvFinQA dev, 3B vs 8B).
#
#   tmux new -s probe
#   CONFIG=gap_probe_convfinqa bash runpod_gap_probe.sh     # resumable: a finished model is skipped
#
# Knobs (environment):
#   CONFIG    configs/<CONFIG>.yaml                                default gap_probe_convfinqa
#   STOP_POD  1 = stop this pod when the script exits             default 1 on Runpod. Stopping
#             releases the GPU and keeps /workspace, so a rerun resumes.
#   HOLD_MIN  after a SUCCESSFUL run, minutes before the stop, to copy results off   default 20
#             (0 for an overnight run nobody is watching). `touch logs/KEEP_POD` keeps the pod up.
#
# stop_pod is runpod_pilot.sh's (and runpod_queue.sh's): keep the three in step.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee -a logs/runpod_gap_probe.log) 2>&1

CONFIG="${CONFIG:-gap_probe_convfinqa}"
HOLD_MIN="${HOLD_MIN:-20}"
STOP_POD="${STOP_POD:-$([[ -n "${RUNPOD_POD_ID:-}" ]] && echo 1 || echo 0)}"
export HF_HUB_OFFLINE=1

step() {
  local name=$1; shift
  echo "[gp] $(date '+%F %T')  start  $name"
  if "$@" >"logs/gp_$name.log" 2>&1; then
    echo "[gp] $(date '+%F %T')  done   $name"
  else
    local rc=$?
    echo "[gp] $(date '+%F %T')  FAILED $name (exit $rc) -- see logs/gp_$name.log"
    return "$rc"
  fi
}

stop_pod() {
  [[ "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" ]] || return 0
  if [[ -e logs/KEEP_POD ]]; then
    echo "[gp] $(date '+%F %T')  logs/KEEP_POD exists: NOT stopping. The pod bills until you stop it."
    return 0
  fi
  echo "[gp] $(date '+%F %T')  stopping pod $RUNPOD_POD_ID (STOP_POD=1; /workspace is kept)"
  sync
  runpodctl pod stop "$RUNPOD_POD_ID" 2>/dev/null ||        # runpodctl v3
    runpodctl stop pod "$RUNPOD_POD_ID" 2>/dev/null ||      # runpodctl v1
    { [[ -n "${RUNPOD_API_KEY:-}" ]] &&
      curl -fsS -X POST "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" \
        -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
        -d '{"action":"stop"}' >/dev/null; } ||
    echo "[gp] WARNING: could not stop the pod -- it is still billing; stop it from the console"
}
trap stop_pod EXIT

# A KEEP_POD left on the /workspace volume by an earlier run would keep this pod up unnoticed
# (2026-11-30); it is only meant for the run that is going on. As in runpod_rebuild.sh.
if [[ -e logs/KEEP_POD ]]; then
  rm -f logs/KEEP_POD
  echo "[gp] removed a logs/KEEP_POD left by an earlier run (touch it again during this run's hold to keep the pod)"
fi

[[ -f "configs/$CONFIG.yaml" ]] || { echo "[gp] no configs/$CONFIG.yaml"; exit 1; }
echo "[gp] $(date '+%F %T')  begin  sha=$(git rev-parse --short HEAD) CONFIG=$CONFIG STOP_POD=$STOP_POD HOLD_MIN=$HOLD_MIN"
[[ -n "$(git status --porcelain --untracked-files=no)" ]] &&
  echo "[gp] WARNING: working tree is dirty; the outputs will say git_dirty: true"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

step cpu_tests env CUDA_VISIBLE_DEVICES="" python -m pytest -q || {
  echo "[gp] CPU tests fail on this environment -- fix that first; nothing else was run"
  exit 1
}

ok=1
# gap_probe runs each model in its own process, then the analysis. A model that fails is logged and
# the rest are still analysed; its exit code is 0 either way, so read the table, not only "done".
step gap_probe python -m kvroute.labels.gap_probe --config "$CONFIG" || ok=0
echo "[gp] ---------------- the gap table (full output: logs/gp_gap_probe.log) ----------------"
grep -E 'FAILED|failed|no output yet|^\[(train|dev|test)\] |-> |\* the 95%|^ +[0-9]\.[0-9]-[0-9]+b -> ' logs/gp_gap_probe.log

echo "[gp] $(date '+%F %T')  end  (ok: $ok)"
if [[ "$ok" == 1 && "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" && "$HOLD_MIN" -gt 0 ]]; then
  echo "[gp] The pod stops in $HOLD_MIN min. Copy the results off now, or: touch logs/KEEP_POD"
  sleep $((HOLD_MIN * 60))
fi
[[ "$ok" == 1 ]]
