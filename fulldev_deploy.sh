#!/usr/bin/env bash
# From the Mac: put the code and the models on one pod and start its shard in tmux.
#   bash fulldev_deploy.sh <host> <port> <shard> [smoke]
#   STUDY=fulltest bash fulldev_deploy.sh ...   # the run (default fulldev); every deploy of a run must agree
# STUDY=fulldev writes /workspace/results/shard<k>/ (as on 2026-12-04); any other study writes
# /workspace/results/<study>/shard<k>/, so a reused volume never mixes two runs. BRANCH (default main)
# is the branch in /tmp/fulldev.bundle.
#   REDEPLOY=1 bash fulldev_deploy.sh <host> <port> <shard>   # rerun a shard whose run has ENDED
# A pod whose tmux session `fd` exists is refused, except with REDEPLOY=1 when its log shows the latest
# run ended (an end line after the last begin: the shard failed or finished and is in its hold). Then:
# touch logs/KEEP_POD (so the old run's stop is skipped), kill the session, wait for the old script to
# exit, unpack and start; KEEP_POD is removed once the new session runs. A running shard is always
# refused. Resume skips every record already written.
# All 8 pods mount ONE network volume at /workspace. Shared and read-only here, staged once by
# `bash fulldev_stage.sh <host0> <port0>`: /workspace/hf, /workspace/bench, /workspace/translators/
# primary_ridge_k8 and /workspace/deploy/{fulldev.bundle,fulldev_models.tgz,SHA256SUMS}. This script
# uploads nothing: it checks SHA256SUMS against the Mac's /tmp/fulldev.bundle and fulldev_models.tgz
# (repo root) and refuses on a mismatch. Each shard writes only /workspace/results/shard<k>/.
# The code (/root/CS2420project) and venv (/root/venv) are per pod, on the container disk.
set -euo pipefail
HOST=$1 PORT=$2 SHARD=$3 SMOKE=${4:-0} REDEPLOY=${REDEPLOY:-0} NSHARD=${NSHARD:-8} HOLD_MIN=${HOLD_MIN:-90}  # NSHARD: pods in the run (all deploys must agree)
case "$SMOKE" in smoke|1) SMOKE=1 ;; 0) ;; *) echo "FAILED: 4th argument must be smoke (or 1), got $SMOKE"; exit 1 ;; esac  # runpod_fulldev.sh runs the smoke only on SMOKE=1
STUDY=${STUDY:-fulldev} BRANCH=${BRANCH:-main}
case "$STUDY" in fulldev) RESROOT=/workspace/results ;; fulltest) RESROOT=/workspace/results/$STUDY ;;
  *) echo "unknown STUDY=$STUDY (fulldev or fulltest)"; exit 1 ;; esac
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p "$PORT" -i "${SSH_KEY:-$HOME/.ssh/id_rsa}" "root@$HOST")
RES=$RESROOT/shard$SHARD
cd "$(dirname "$0")"
# The pod's shard state: NONE (no tmux session fd), ENDED (session up, the log's latest run has an end
# line: in its hold), RUNNING (session up, no end line yet). Kept identical in the pod script below.
STATE_SH='if ! tmux has-session -t fd 2>/dev/null; then echo NONE; else
  awk '"'"'/\] .*  begin  /{e=0} /\] .*  end  /{e=1} END{print (e ? "ENDED" : "RUNNING")}'"'"' \
    '"$RES"'/logs/runpod_fulldev.log 2>/dev/null || echo RUNNING; fi'
# refuse before shipping anything: a live run's model files must never be replaced
state=$("${SSH[@]}" "$STATE_SH")
case "$state" in
  NONE) ;;
  ENDED) [[ "$REDEPLOY" == 1 ]] || {
    echo "shard's last run ended but its tmux session (in the hold) is up; rerun with REDEPLOY=1 to replace it"; exit 1; } ;;
  *) echo "shard still running on this pod ($state): refusing (REDEPLOY=1 applies only to an ended run)"; exit 1 ;;
esac
# the shared deploy artifacts must be the Mac's current ones (hashes, so a stale volume is caught)
for f in /tmp/fulldev.bundle fulldev_models.tgz; do
  [[ -f "$f" ]] || { echo "missing $f on the Mac"; exit 1; }
done
want=$(printf '%s  fulldev.bundle\n%s  fulldev_models.tgz\n' \
  "$(shasum -a 256 /tmp/fulldev.bundle | cut -d' ' -f1)" "$(shasum -a 256 fulldev_models.tgz | cut -d' ' -f1)" | sort)
have=$("${SSH[@]}" "sort /workspace/deploy/SHA256SUMS 2>/dev/null" | sed 's/ \*/  /') || true
[[ "$want" == "$have" ]] || {
  echo "the shared volume's /workspace/deploy does not match this Mac's fulldev.bundle / fulldev_models.tgz"
  echo "run: bash fulldev_stage.sh <host0> <port0>   (once, before any deploy)"; exit 1; }
"${SSH[@]}" bash -s -- "$SHARD" "$SMOKE" "$REDEPLOY" "$NSHARD" "$STUDY" "$BRANCH" "$RES" "$HOLD_MIN" <<'POD'
set -euo pipefail
SHARD=$1 SMOKE=$2 REDEPLOY=$3 NSHARD=$4 STUDY=$5 BRANCH=$6 RES=$7 HOLD_MIN=$8
KEEP=$RES/logs/KEEP_POD
# the same probe as STATE_SH on the Mac side (keep them in step)
if ! tmux has-session -t fd 2>/dev/null; then state=NONE
else state=$(awk '/\] .*  begin  /{e=0} /\] .*  end  /{e=1} END{print (e ? "ENDED" : "RUNNING")}' \
  "$RES"/logs/runpod_fulldev.log 2>/dev/null || echo RUNNING); fi
if [[ "$state" == ENDED && "$REDEPLOY" == 1 ]]; then
  # the old run is in its hold: keep it from stopping the pod, then end it
  mkdir -p "$RES/logs" && touch "$KEEP"
  echo "redeploy: $KEEP set; killing the ended shard's tmux session"
  tmux kill-session -t fd 2>/dev/null || true
  # anchored: the old script's processes only (a tmux server's own command line may also name it)
  for _ in $(seq 1 60); do pgrep -f '^bash runpod_fulldev[.]sh' >/dev/null || break; sleep 1; done
  if pgrep -f '^bash runpod_fulldev[.]sh' >/dev/null; then
    echo "redeploy: the old runpod_fulldev.sh is still alive after 60 s; killing it"
    pkill -KILL -f '^bash runpod_fulldev[.]sh' || true; sleep 1
  fi
elif [[ "$state" != NONE ]]; then
  echo "shard on this pod is $state: refusing (REDEPLOY=1 replaces only an ended run)"; exit 1
fi
PODID="${RUNPOD_POD_ID:-$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^RUNPOD_POD_ID=//p' || true)}"
APIKEY="${RUNPOD_API_KEY:-$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^RUNPOD_API_KEY=//p' || true)}"
if [[ -n "$PODID" ]]; then echo "pod id: $PODID"
else echo "WARNING: no RUNPOD_POD_ID found: this pod will not stop itself; stop it from the console"; fi
# the files on the volume must match their SHA256SUMS (the Mac-side check compared only the sums file)
( cd /workspace/deploy && sha256sum -c --quiet SHA256SUMS ) || {
  echo "ABORT: /workspace/deploy files do not match SHA256SUMS (corrupt or half-written); rerun fulldev_stage.sh"; exit 1; }
cd /root
[[ -d CS2420project ]] || git clone -q -b "$BRANCH" /workspace/deploy/fulldev.bundle CS2420project
cd CS2420project && git fetch -q /workspace/deploy/fulldev.bundle "$BRANCH" && git checkout -q FETCH_HEAD
tar xzf /workspace/deploy/fulldev_models.tgz
mkdir -p "$RES/logs" "$RES/recompute" kvroute/data/translators
# point logs and records at THIS run's folder (a pod reused from another study has old links)
ln -sfn "$RES/logs" logs
ln -sfn "$RES/recompute" kvroute/data/recompute
[[ -e kvroute/data/bench || -L kvroute/data/bench ]] || ln -s /workspace/bench kvroute/data/bench
[[ -e kvroute/data/translators/primary_ridge_k8 || -L kvroute/data/translators/primary_ridge_k8 ]] || ln -s /workspace/translators/primary_ridge_k8 kvroute/data/translators/primary_ridge_k8
grep -qx logs .git/info/exclude || echo logs >> .git/info/exclude
[[ -f /root/venv/bin/activate ]] || HF_HOME=/workspace/hf KVROUTE_ENV=/root/venv bash setup_cluster.sh > "$RES/logs/setup.log" 2>&1
# ids and key go through a private file, not the tmux command line (visible in ps)
( umask 077
  { echo "RUNPOD_POD_ID='$PODID'"; if [[ -n "$APIKEY" ]]; then echo "RUNPOD_API_KEY='$APIKEY'"; fi; } > /root/.fd_env )
tmux new -d -s fd "set -a; source /root/.fd_env; set +a; source /root/venv/bin/activate && export HF_HOME=/workspace/hf && STUDY=$STUDY SHARD=$SHARD NSHARD=$NSHARD SMOKE=$SMOKE HOLD_MIN=$HOLD_MIN bash runpod_fulldev.sh"
tmux has-session -t fd 2>/dev/null || { echo "the tmux session did not start"; exit 1; }
# only now: until the new session runs, a leftover old process must not stop the pod
rm -f "$KEEP"
echo "started $STUDY shard $SHARD (smoke=$SMOKE redeploy=$REDEPLOY) -> $RES"
POD
