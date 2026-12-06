#!/usr/bin/env bash
# One shard of a sharded selector run on one A40 pod (spec section 4). Setup as CLAUDE.md
# "Pods: code and venv on /root"; fulldev_models.tgz unpacked at the repo root by fulldev_deploy.sh.
#
#   SHARD=3 NSHARD=8 bash runpod_fulldev.sh   # shard 3 of NSHARD (default 8); SMOKE=1 on the first pod only
# STUDY picks the configs labels_<STUDY>_{convfinqa,convqa}: fulldev (default, all of dev, 2026-12-04)
# or fulltest (the dev winners on all of test, RUNBOOK_fulltest.md). The smoke run always reads dev.
# Resumable: rerun the same command; finished records are skipped.
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec > >(tee -a logs/runpod_fulldev.log) 2>&1
SHARD="${SHARD:?set SHARD=0..7}"; NSHARD="${NSHARD:-8}"; SMOKE="${SMOKE:-0}"; STUDY="${STUDY:-fulldev}"
case "$STUDY" in
  fulldev) SPLIT=dev ;;
  fulltest) SPLIT=test ;;
  *) echo "[fd] unknown STUDY=$STUDY (fulldev or fulltest)"; exit 1 ;;
esac
STOP_POD="${STOP_POD:-$([[ -n "${RUNPOD_POD_ID:-}" ]] && echo 1 || echo 0)}"
MAX_HOURS="${MAX_HOURS:-24}"
# HOLD_MIN: minutes to wait before the stop (pass or fail) so fulldev_poll.sh can copy results home;
# `touch logs/KEEP_POD` keeps the pod.
HOLD_MIN="${HOLD_MIN:-90}"
export HF_HUB_OFFLINE=1
# stop_pod and step: as runpod_rebuild.sh (keep them in step)
step() {
  local name=$1; shift
  # MAX_HOURS: the watchdog touches logs/.maxhours before it kills the running step, so a step the
  # main shell starts in the moment before the watchdog's TERM reaches it never runs.
  [[ -e logs/.maxhours ]] && { echo "[fd] $(date '+%F %T')  skip   $name (MAX_HOURS reached)"; return 1; }
  echo "[fd] $(date '+%F %T')  start  $name"
  if "$@" >"logs/fd_$name.log" 2>&1; then echo "[fd] $(date '+%F %T')  done   $name"
  else local rc=$?; echo "[fd] $(date '+%F %T')  FAILED $name (exit $rc) -- see logs/fd_$name.log"; return "$rc"; fi
}
stop_pod() {
  [[ "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" ]] || return 0
  [[ -e logs/KEEP_POD ]] && { echo "[fd] logs/KEEP_POD: NOT stopping"; return 0; }
  echo "[fd] $(date '+%F %T')  stopping pod $RUNPOD_POD_ID"; sync
  runpodctl pod stop "$RUNPOD_POD_ID" 2>/dev/null || runpodctl stop pod "$RUNPOD_POD_ID" 2>/dev/null ||
    echo "[fd] WARNING: could not stop the pod -- stop it from the console"
}
echo "[fd] $(date '+%F %T')  begin  sha=$(git rev-parse --short HEAD) study=$STUDY split=$SPLIT shard=$SHARD/$NSHARD smoke=$SMOKE"
ok=0; WATCHDOG=""; CLEANED=0
# Every exit path from here on (a failed pre-check, a failed step, a signal, the MAX_HOURS watchdog)
# runs this once: log the end line the poller parses, hold so results can be copied, then stop the pod.
cleanup() {
  [[ "$CLEANED" == 1 ]] && return 0
  CLEANED=1; trap - EXIT
  # A signal during cleanup ends only the hold: a foreground sleep would defer it, and exit 143 would
  # then skip stop_pod. Set before the end line so no signal reaches the exit path before this.
  trap 'echo "[fd] $(date "+%F %T")  hold interrupted"' TERM INT HUP
  # The watchdog goes first (and its sleep, which would hold the tee pipe open), so it cannot end the
  # hold below by firing during it. Its own TERM, if it already sent it, was just absorbed above.
  if [[ -n "$WATCHDOG" ]]; then
    pkill -TERM -P "$WATCHDOG" 2>/dev/null; kill "$WATCHDOG" 2>/dev/null; wait "$WATCHDOG" 2>/dev/null
  fi
  echo "[fd] $(date '+%F %T')  end  shard=$SHARD (all steps ok: $ok)"
  # The hold applies on every exit path, MAX_HOURS included: the poller needs the end line and the
  # hold to mirror the results before the pod stops (HOLD_MIN=0 skips it).
  if [[ "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" && "$HOLD_MIN" -gt 0 ]]; then
    echo "[fd] $(date '+%F %T')  holding $HOLD_MIN min before the stop (touch logs/KEEP_POD to keep the pod)"
    sleep $((HOLD_MIN * 60)) & wait $!
    kill $! 2>/dev/null  # an interrupted wait leaves the sleep running; it would hold the tee pipe open
  fi
  stop_pod
}
trap cleanup EXIT
trap 'ok=0; exit 143' TERM INT HUP
rm -f logs/.maxhours
# logs/ lives on /workspace, so a KEEP_POD from an earlier run (or a redeploy) survives into this one;
# as runpod_rebuild.sh, clear it so this run's stop is not silently skipped.
if [[ -e logs/KEEP_POD ]]; then
  rm -f logs/KEEP_POD
  echo "[fd] removed a logs/KEEP_POD left by an earlier run (touch it again during this run's hold to keep the pod)"
fi
# MAX_HOURS watchdog. It kills ONLY the labelling / CPU-test python (matched by its command line), then
# TERMs this shell, whose trap runs cleanup: end line, hold, stop. Never `pkill -P ... -v`: in procps
# -v negates the whole match, -P included, so it would TERM nearly every process on the pod (sshd,
# tmux, Jupyter). `.maxhours` first, so step() refuses to start anything after the kill.
if [[ "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" && "$MAX_HOURS" != 0 ]]; then
  MAIN=$$
  ( sleep $((MAX_HOURS * 3600)); echo "[fd] $(date '+%F %T')  MAX_HOURS ($MAX_HOURS h) reached"
    touch logs/.maxhours
    pkill -TERM -f 'kvroute[.]labels[.]run|python -m pytest' 2>/dev/null
    kill -TERM "$MAIN" ) 2>/dev/null &  # stderr: only "Terminated" when cleanup ends its sleep
  WATCHDOG=$!
fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A40 || { echo "[fd] not an A40: TTFTs would not compare"; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || echo "[fd] WARNING: dirty tree; records will say git_dirty: true"
python -m kvroute.check_staged llama-3.2-3b llama-3.1-8b || exit 1
[[ -f kvroute/data/translators/primary_ridge_k8/ridge.json ]] || { echo "[fd] translator missing"; exit 1; }
python -m kvroute.manifest verify kvroute/data/predict kvroute/data/predict/MANIFEST.json ||
  { echo "[fd] the model archive does not verify -- nothing was run"; exit 1; }
# RaReCache's basis (fulltest): fitted once on pod 0 by fulldev_stage.sh, on the shared volume
for c in "labels_${STUDY}_convfinqa" "labels_${STUDY}_convqa"; do
  python - "$c" <<'PY' || { echo "[fd] RaReCache's basis is missing for $c: rerun fulldev_stage.sh"; exit 1; }
import sys
from kvroute.config import load_config
from kvroute.translate.rare import basis_exists
cfg = load_config(sys.argv[1])
if any("rare" in c.split("_") for c in cfg["conditions"]):
    raise SystemExit(0 if basis_exists(cfg, cfg.get_path("rare.basis")) else 1)
PY
done
step cpu_tests env CUDA_VISIBLE_DEVICES="" python -m pytest -q || { echo "[fd] CPU tests fail here"; exit 1; }

if [[ "$SMOKE" == 1 ]]; then
  rm -f kvroute/data/recompute/labels_"${STUDY}"_*.dryrun*.jsonl
  step smoke_convfinqa python -m kvroute.labels.run --config "labels_${STUDY}_convfinqa" --rollout src --split dev --dry-run ||
    { echo "[fd] smoke failed"; exit 1; }
  step smoke_convqa python -m kvroute.labels.run --config "labels_${STUDY}_convqa" --rollout src --split dev --dry-run ||
    { echo "[fd] smoke failed"; exit 1; }
  STUDY="$STUDY" python - <<'PY' || { echo "[fd] stopping: the smoke check failed"; exit 1; }
import collections, glob, json, os, re
from kvroute.config import load_config
bad = False
study = os.environ["STUDY"]
for cfg in (f"labels_{study}_convfinqa", f"labels_{study}_convqa"):
    seen, sel = collections.Counter(), collections.defaultdict(list)
    for p in glob.glob(f"kvroute/data/recompute/{cfg}.src*.dryrun*.jsonl"):
        for line in open(p, encoding="utf-8"):
            o = json.loads(line)
            if "_meta" in o:
                continue
            seen[o["condition"]] += 1
            if o["condition"].startswith("recompute_") and o["condition"] != "recompute_evidence":
                sel[o["condition"]].append((o.get("features") or {}).get("selector_ms"))
    print(f"[fd] {cfg} smoke records per condition:", dict(sorted(seen.items())))
    missing = [c for c in load_config(cfg)["conditions"] if not seen.get(c)]
    nosel = [c for c, v in sel.items() if any(x is None for x in v)]
    print(f"[fd] {cfg} missing:", missing, "| no selector_ms:", nosel)
    bad |= bool(missing or nosel)
# run.py's legitimate skip: "[skip] <conv> turn N <cond>: <conv> turn N: no annotated evidence, so no '<name>'"
legit = re.compile(r"no annotated evidence, so no '")
for name in ("smoke_convfinqa", "smoke_convqa"):
    for line in open(f"logs/fd_{name}.log", encoding="utf-8", errors="replace"):
        if "[skip]" in line and not legit.search(line):
            print("[fd] unexpected skip:", line.rstrip())
            bad = True
raise SystemExit(1 if bad else 0)
PY
fi

ok=1
step convfinqa python -m kvroute.labels.run --config "labels_${STUDY}_convfinqa" --rollout src --split "$SPLIT" --shard "$SHARD/$NSHARD" || ok=0
step convqa python -m kvroute.labels.run --config "labels_${STUDY}_convqa" --rollout src --split "$SPLIT" --shard "$SHARD/$NSHARD" || ok=0
[[ "$ok" == 1 ]]
