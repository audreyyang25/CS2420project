#!/usr/bin/env bash
# From the Mac: put the code and the models on one pod and start its shard in tmux.
#   bash fulldev_deploy.sh <host> <port> <shard> [smoke]
#   REDEPLOY=1 bash fulldev_deploy.sh <host> <port> <shard>   # rerun a shard whose run has ENDED
# A pod whose tmux session `fd` exists is refused, except with REDEPLOY=1 when its log shows the latest
# run ended (an end line after the last begin: the shard failed or finished and is in its hold). Then:
# touch logs/KEEP_POD (so the old run's stop is skipped), kill the session, wait for the old script to
# exit, unpack and start; KEEP_POD is removed once the new session runs. A running shard is always
# refused. Resume skips every record already written.
# Expects on the Mac: /tmp/fulldev.bundle (git bundle create /tmp/fulldev.bundle fulldev-selectors)
# and fulldev_models.tgz at the repo root. On the pod: models staged in /workspace/hf (stage_models.sh)
# and the translator at /workspace/translators/primary_ridge_k8.
set -euo pipefail
HOST=$1 PORT=$2 SHARD=$3 SMOKE=${4:-0} REDEPLOY=${REDEPLOY:-0}
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p "$PORT" -i "$HOME/.ssh/id_rsa" "root@$HOST")
SCP=(scp -q -o BatchMode=yes -o StrictHostKeyChecking=accept-new -P "$PORT" -i "$HOME/.ssh/id_rsa")
# The pod's shard state: NONE (no tmux session fd), ENDED (session up, the log's latest run has an end
# line: in its hold), RUNNING (session up, no end line yet). Kept identical in the pod script below.
STATE_SH='if ! tmux has-session -t fd 2>/dev/null; then echo NONE; else
  awk '"'"'/\] .*  begin  /{e=0} /\] .*  end  /{e=1} END{print (e ? "ENDED" : "RUNNING")}'"'"' \
    /workspace/results/logs/runpod_fulldev.log 2>/dev/null || echo RUNNING; fi'
# refuse before shipping anything: a live run's model files must never be replaced
state=$("${SSH[@]}" "$STATE_SH")
case "$state" in
  NONE) ;;
  ENDED) [[ "$REDEPLOY" == 1 ]] || {
    echo "shard's last run ended but its tmux session (in the hold) is up; rerun with REDEPLOY=1 to replace it"; exit 1; } ;;
  *) echo "shard still running on this pod ($state): refusing (REDEPLOY=1 applies only to an ended run)"; exit 1 ;;
esac
"${SCP[@]}" /tmp/fulldev.bundle fulldev_models.tgz "root@$HOST:/workspace/"
"${SSH[@]}" bash -s -- "$SHARD" "$SMOKE" "$REDEPLOY" <<'POD'
set -euo pipefail
SHARD=$1 SMOKE=$2 REDEPLOY=$3
KEEP=/workspace/results/logs/KEEP_POD
# the same probe as STATE_SH on the Mac side (keep them in step)
if ! tmux has-session -t fd 2>/dev/null; then state=NONE
else state=$(awk '/\] .*  begin  /{e=0} /\] .*  end  /{e=1} END{print (e ? "ENDED" : "RUNNING")}' \
  /workspace/results/logs/runpod_fulldev.log 2>/dev/null || echo RUNNING); fi
if [[ "$state" == ENDED && "$REDEPLOY" == 1 ]]; then
  # the old run is in its hold: keep it from stopping the pod, then end it
  mkdir -p /workspace/results/logs && touch "$KEEP"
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
cd /root
[[ -d CS2420project ]] || git clone -q -b fulldev-selectors /workspace/fulldev.bundle CS2420project
cd CS2420project && git fetch -q /workspace/fulldev.bundle fulldev-selectors && git checkout -q FETCH_HEAD
tar xzf /workspace/fulldev_models.tgz
mkdir -p /workspace/results/logs /workspace/results/recompute kvroute/data/translators
[[ -e logs ]] || ln -s /workspace/results/logs logs
[[ -e kvroute/data/recompute ]] || ln -s /workspace/results/recompute kvroute/data/recompute
[[ -e kvroute/data/translators/primary_ridge_k8 ]] || ln -s /workspace/translators/primary_ridge_k8 kvroute/data/translators/primary_ridge_k8
grep -qx logs .git/info/exclude || echo logs >> .git/info/exclude
[[ -f /root/venv/bin/activate ]] || HF_HOME=/workspace/hf KVROUTE_ENV=/root/venv bash setup_cluster.sh > /workspace/results/logs/setup.log 2>&1
# ids and key go through a private file, not the tmux command line (visible in ps)
( umask 077
  { echo "RUNPOD_POD_ID='$PODID'"; if [[ -n "$APIKEY" ]]; then echo "RUNPOD_API_KEY='$APIKEY'"; fi; } > /root/.fd_env )
tmux new -d -s fd "set -a; source /root/.fd_env; set +a; source /root/venv/bin/activate && export HF_HOME=/workspace/hf && SHARD=$SHARD SMOKE=$SMOKE bash runpod_fulldev.sh"
tmux has-session -t fd 2>/dev/null || { echo "the tmux session did not start"; exit 1; }
# only now: until the new session runs, a leftover old process must not stop the pod
rm -f "$KEEP"
echo "started shard $SHARD (smoke=$SMOKE redeploy=$REDEPLOY)"
POD
