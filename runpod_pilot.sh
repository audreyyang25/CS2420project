#!/usr/bin/env bash
# The ConvFinQA gap pilot on one pod (added 2026-11-28): does the 8B beat the 3B by enough to route
# on? One labelling pass per prompt style, then a GO / UNCLEAR / NO-GO report for each. Why, and how
# to read the report: CLAUDE.md > Benchmarks (convfinqa). Pod setup: CLAUDE.md > "The ConvFinQA
# pilot on a pod".
#
#   tmux new -s pilot
#   bash runpod_pilot.sh                     # resumable: rerun the same command after any crash
#   LIMIT=150 bash runpod_pilot.sh           # more conversations, when a verdict is UNCLEAR
#
# Steps (full output of each in logs/rp_<step>.log; progress in logs/runpod_pilot.log):
#   cpu_tests     the CPU suite on THIS environment (transformers 5 here, 4.x on the Mac)
#   smoke         5 real ConvFinQA conversations, short decodes: both models load, the chat template
#                 keeps the shared prefix, the scorer runs. Minutes. Writes *.dryrun.jsonl, which
#                 the gap report skips.
#   <style>       per style in STYLES: the down pair on the 8B's own history, cold + nohist, train
#                 split, LIMIT conversations -> kvroute/data/pilot/labels_pilot_convfinqa_<style>.src.jsonl
#   <style>_gap   python -m kvroute.labels.gap -> kvroute/data/pilot/gap_<style>.{csv,json}
#
# Knobs (environment):
#   STYLES    prompt styles, in order          default "direct reasoning" (direct's answers are
#                                              short, so its verdict arrives first)
#   LIMIT     train conversations per style    default 60 (a gap CI of roughly +-10 points)
#   STOP_POD  1 = stop this pod when the script exits   default 1 on Runpod. Stopping releases the
#             GPU and keeps /workspace, so a rerun resumes.
#   HOLD_MIN  after a SUCCESSFUL run, minutes to keep the pod up so the results can be copied off
#             before it stops   default 20. `touch logs/KEEP_POD` to keep it up past that.
#
# Only quality fields matter here (greedy decoding), so a shared card is fine and the timings in
# these records are not results. Needs ConvFinQA and both models staged first (CLAUDE.md).
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee -a logs/runpod_pilot.log) 2>&1

STYLES="${STYLES:-direct reasoning}"
LIMIT="${LIMIT:-60}"
HOLD_MIN="${HOLD_MIN:-20}"
STOP_POD="${STOP_POD:-$([[ -n "${RUNPOD_POD_ID:-}" ]] && echo 1 || echo 0)}"
PILOT=kvroute/data/pilot
export HF_HUB_OFFLINE=1

step() {
  local name=$1; shift
  echo "[rp] $(date '+%F %T')  start  $name"
  if "$@" >"logs/rp_$name.log" 2>&1; then
    echo "[rp] $(date '+%F %T')  done   $name"
  else
    local rc=$?
    echo "[rp] $(date '+%F %T')  FAILED $name (exit $rc) -- see logs/rp_$name.log"
    return "$rc"
  fi
}

stop_pod() {  # the same as runpod_queue.sh's stop_pod, plus logs/KEEP_POD: keep the two in step
  [[ "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" ]] || return 0
  if [[ -e logs/KEEP_POD ]]; then
    echo "[rp] $(date '+%F %T')  logs/KEEP_POD exists: NOT stopping. The pod bills until you stop it."
    return 0
  fi
  echo "[rp] $(date '+%F %T')  stopping pod $RUNPOD_POD_ID (STOP_POD=1; /workspace is kept)"
  sync
  runpodctl pod stop "$RUNPOD_POD_ID" 2>/dev/null ||        # runpodctl v3
    runpodctl stop pod "$RUNPOD_POD_ID" 2>/dev/null ||      # runpodctl v1
    { [[ -n "${RUNPOD_API_KEY:-}" ]] &&
      curl -fsS -X POST "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" \
        -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
        -d '{"action":"stop"}' >/dev/null; } ||
    echo "[rp] WARNING: could not stop the pod -- it is still billing; stop it from the console"
}
trap stop_pod EXIT

for s in $STYLES; do
  [[ -f "configs/labels_pilot_convfinqa_$s.yaml" ]] ||
    { echo "[rp] unknown style '$s': no configs/labels_pilot_convfinqa_$s.yaml"; exit 1; }
done
[[ -f kvroute/data/bench/convfinqa/data/train.json ]] || {
  echo "[rp] ConvFinQA is not staged. First: STAGE_70B=0 STAGE_CALIB=0 bash stage_models.sh"
  exit 1
}

echo "[rp] $(date '+%F %T')  begin  sha=$(git rev-parse --short HEAD) STYLES='$STYLES' LIMIT=$LIMIT STOP_POD=$STOP_POD"
[[ -n "$(git status --porcelain --untracked-files=no)" ]] &&
  echo "[rp] WARNING: working tree is dirty; every record will say git_dirty: true"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

step cpu_tests env CUDA_VISIBLE_DEVICES="" python -m pytest -q || {
  echo "[rp] CPU tests fail on this environment -- fix that first; nothing else was run"
  exit 1
}

smoke() {  # --dry-run: 5 conversations, 64-token decodes, a .dryrun file. Direct style: short answers
  python -m kvroute.labels.run --config labels_pilot_convfinqa_direct --rollout src --split train --dry-run
}
step smoke smoke || {
  echo "[rp] the models do not load or run on ConvFinQA -- see logs/rp_smoke.log; nothing else was run"
  exit 1
}

label() {
  python -m kvroute.labels.run --config "labels_pilot_convfinqa_$1" --rollout src --split train --limit "$LIMIT"
}
gap() {  # quoted: the report globs, and skips the smoke step's dry-run file
  python -m kvroute.labels.gap "$PILOT/labels_pilot_convfinqa_$1*.jsonl" --out "$PILOT/gap_$1"
}

ok=1
for s in $STYLES; do
  if step "$s" label "$s" && step "${s}_gap" gap "$s"; then
    echo "[rp] ---------------- $s: report (also in $PILOT/gap_$s.json) ----------------"
    grep -v '^\[gap\]' "logs/rp_${s}_gap.log"
  else
    ok=0
  fi
done

echo "[rp] $(date '+%F %T')  end  (all steps ok: $ok)"
if [[ "$ok" == 1 && "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" && "$HOLD_MIN" -gt 0 ]]; then
  echo "[rp] The pod stops in $HOLD_MIN min. Copy the results off now, e.g.:"
  echo "[rp]     runpodctl send $PILOT          (then on your machine: runpodctl receive <code>)"
  echo "[rp]   or keep it up:  touch logs/KEEP_POD   (it then bills until you stop it)"
  sleep $((HOLD_MIN * 60))
fi
[[ "$ok" == 1 ]]
