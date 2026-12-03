#!/usr/bin/env bash
# From the Mac: put the code and the models on one pod and start its shard in tmux.
#   bash fulldev_deploy.sh <host> <port> <shard> [smoke]
# Expects on the Mac: /tmp/fulldev.bundle (git bundle create /tmp/fulldev.bundle fulldev-selectors)
# and fulldev_models.tgz at the repo root. On the pod: models staged in /workspace/hf (stage_models.sh)
# and the translator at /workspace/translators/primary_ridge_k8.
set -euo pipefail
HOST=$1 PORT=$2 SHARD=$3 SMOKE=${4:-0}
SSH=(ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p "$PORT" -i "$HOME/.ssh/id_rsa" "root@$HOST")
SCP=(scp -q -o BatchMode=yes -o StrictHostKeyChecking=accept-new -P "$PORT" -i "$HOME/.ssh/id_rsa")
# refuse before shipping anything: a live run's model files must never be replaced
if "${SSH[@]}" 'tmux has-session -t fd 2>/dev/null'; then
  echo "shard already running on this pod; kill it with tmux kill-session -t fd to redeploy"; exit 1
fi
"${SCP[@]}" /tmp/fulldev.bundle fulldev_models.tgz "root@$HOST:/workspace/"
"${SSH[@]}" bash -s -- "$SHARD" "$SMOKE" <<'POD'
set -euo pipefail
SHARD=$1 SMOKE=$2
tmux has-session -t fd 2>/dev/null &&
  { echo "shard already running on this pod; kill it with tmux kill-session -t fd to redeploy"; exit 1; }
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
echo "started shard $SHARD (smoke=$SMOKE)"
POD
