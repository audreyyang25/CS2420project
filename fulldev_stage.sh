#!/usr/bin/env bash
# From the Mac, ONCE, against pod 0, before any fulldev_deploy.sh: fill the shared network volume
# (mounted at /workspace on all 8 pods) with everything the shards only read.
#   bash fulldev_stage.sh <host0> <port0>
# Stages: /workspace/translators/primary_ridge_k8 (rsync from the Mac), /workspace/deploy/{fulldev.bundle,
# fulldev_models.tgz,SHA256SUMS} (uploaded only when the pod's hash differs), /workspace/hf (3B + 8B) and
# /workspace/bench (benchmarks, through the repo's kvroute/data/bench link). Needs on the Mac:
# /tmp/fulldev.bundle (git bundle create /tmp/fulldev.bundle fulldev-selectors) and fulldev_models.tgz
# at the repo root. HF_TOKEN must be a pod environment variable (set in the pod's console).
# Resumable: rerun after a failure. Bash 3.2 (the Mac's /bin/bash).
# STUDY=fulltest also fits RaReCache's basis on pod 0 (once per benchmark, from its train conversations;
# a few minutes on the A40) into /workspace/translators/primary_ridge_k8/rare_task/, which every shard
# reads through its translator link, and runs its fidelity check (log: /workspace/deploy/rare_<study>.log).
# BRANCH (default main): the branch in the bundle. TRANSLATOR: the Mac's 3B -> 8B translator folder.
set -euo pipefail
HOST=${1:?host} PORT=${2:?port}
cd "$(dirname "$0")"
STUDY=${STUDY:-fulldev} BRANCH=${BRANCH:-main}
TRANSLATOR=${TRANSLATOR:-$PWD/kvroute/data/translators/primary_ridge_k8}
BUNDLE=/tmp/fulldev.bundle TGZ=fulldev_models.tgz
for f in "$BUNDLE" "$TGZ" "$TRANSLATOR/ridge.json"; do
  [[ -f "$f" ]] || { echo "FAILED: missing $f on the Mac"; exit 1; }
done
SSHO=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -i "${SSH_KEY:-$HOME/.ssh/id_rsa}")
SSH=(ssh "${SSHO[@]}" -p "$PORT" "root@$HOST")
RSH="ssh ${SSHO[*]} -p $PORT"
fail() { echo "FAILED: $*"; exit 1; }
"${SSH[@]}" "mkdir -p /workspace/translators /workspace/deploy /workspace/bench /workspace/hf" || fail "cannot reach the pod"

echo "[stage] translator -> /workspace/translators/primary_ridge_k8 (rsync, resumable)"
# no perms/owner/group: the network volume has refused chmod (rsync -a would exit 23)
RSYNC=(rsync -rlt --no-perms --no-owner --no-group --partial -e "$RSH")
"${RSYNC[@]}" "$TRANSLATOR/" "root@$HOST:/workspace/translators/primary_ridge_k8/" || fail "translator rsync"
# verify every file by hash, both ways (a missing, extra or altered file is a mismatch); RaReCache's
# basis folders (rare*/) are fitted on the pod, not shipped, so they are left out of the comparison
LISTCMD='find . -type f -not -path "./rare*" -print0 | sort -z | xargs -0 HASHER'
mac_h=$(cd "$TRANSLATOR" && eval "${LISTCMD/HASHER/shasum -a 256}")
pod_h=$("${SSH[@]}" "cd /workspace/translators/primary_ridge_k8 && ${LISTCMD/HASHER/sha256sum}") || fail "cannot hash the translator on the pod"
[[ -n "$mac_h" && "$mac_h" == "$pod_h" ]] || {
  echo "translator hash mismatch (Mac vs /workspace/translators/primary_ridge_k8):"
  diff <(echo "$mac_h") <(echo "$pod_h") || true
  fail "the translator on the volume is not the Mac's"; }
echo "[stage] translator verified: $(echo "$mac_h" | wc -l | tr -d ' ') files match by sha256"

b=$(shasum -a 256 "$BUNDLE" | cut -d' ' -f1); t=$(shasum -a 256 "$TGZ" | cut -d' ' -f1)
want=$(printf '%s  fulldev.bundle\n%s  fulldev_models.tgz\n' "$b" "$t" | sort)
have=$("${SSH[@]}" "cd /workspace/deploy 2>/dev/null && sha256sum fulldev.bundle fulldev_models.tgz 2>/dev/null | sort" || true)
if [[ "$want" == "$have" ]]; then
  echo "[stage] /workspace/deploy already matches the Mac; no upload"
else
  echo "[stage] uploading the bundle and the model archive to /workspace/deploy"
  "${RSYNC[@]}" "$BUNDLE" "$TGZ" "root@$HOST:/workspace/deploy/" || fail "deploy upload"
  "${SSH[@]}" "cd /workspace/deploy && sha256sum fulldev.bundle fulldev_models.tgz > SHA256SUMS" || fail "SHA256SUMS"
  have=$("${SSH[@]}" "sort /workspace/deploy/SHA256SUMS")
  [[ "$want" == "$have" ]] || fail "the uploaded files' hashes differ from the Mac's"
fi

"${SSH[@]}" bash -s -- "$STUDY" "$BRANCH" <<'POD' || fail "pod-side staging (see above)"
set -euo pipefail
STUDY=$1 BRANCH=$2
if tmux has-session -t fd 2>/dev/null; then
  echo "tmux session fd is running on this pod; staging re-checks-out /root/CS2420project under it. Refusing."; exit 1
fi
HF_TOKEN="${HF_TOKEN:-$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^HF_TOKEN=//p' || true)}"
export HF_TOKEN
cd /root
[[ -d CS2420project ]] || git clone -q -b "$BRANCH" /workspace/deploy/fulldev.bundle CS2420project
cd CS2420project && git fetch -q /workspace/deploy/fulldev.bundle "$BRANCH" && git checkout -q FETCH_HEAD
tar xzf /workspace/deploy/fulldev_models.tgz
[[ -f /root/venv/bin/activate ]] || HF_HOME=/workspace/hf KVROUTE_ENV=/root/venv bash setup_cluster.sh
mkdir -p kvroute/data
[[ -e kvroute/data/bench || -L kvroute/data/bench ]] || ln -s /workspace/bench kvroute/data/bench
source /root/venv/bin/activate
bench_ok() {
  local d f
  for d in coqa quac; do
    [[ -n "$(find /workspace/bench/$d -name '*.parquet' -print -quit 2>/dev/null)" ]] || { echo "bench check: no parquet under /workspace/bench/$d"; return 1; }
  done
  for f in train.json dev.json; do
    [[ -f /workspace/bench/convfinqa/raw/data/$f ]] || { echo "bench check: missing /workspace/bench/convfinqa/raw/data/$f"; return 1; }
  done
}
if HF_HOME=/workspace/hf python -m kvroute.check_staged llama-3.2-3b llama-3.1-8b >/dev/null 2>&1 && bench_ok; then
  echo "[stage] models and benchmarks already staged; HF_TOKEN not needed"
else
  [[ -n "$HF_TOKEN" ]] || { echo "staging is needed (models or benchmarks incomplete) but HF_TOKEN is not set in the pod's environment (set it as a pod env var, restart the pod)"; exit 1; }
  HF_HOME=/workspace/hf STAGE_70B=0 STAGE_CALIB=0 bash stage_models.sh
  HF_HOME=/workspace/hf python -m kvroute.check_staged llama-3.2-3b llama-3.1-8b
  bench_ok
fi
[[ -f /workspace/translators/primary_ridge_k8/ridge.json ]] || { echo "translator missing on the volume"; exit 1; }
# RaReCache's basis, once, on this pod's GPU, for every config of the study that runs recompute_rare
mkdir -p kvroute/data/translators
[[ -e kvroute/data/translators/primary_ridge_k8 || -L kvroute/data/translators/primary_ridge_k8 ]] ||
  ln -s /workspace/translators/primary_ridge_k8 kvroute/data/translators/primary_ridge_k8
for c in "labels_${STUDY}_convfinqa" "labels_${STUDY}_convqa"; do
  need=$(HF_HOME=/workspace/hf python - "$c" <<'PY'
import sys
from kvroute.config import load_config
from kvroute.translate.rare import basis_exists
cfg = load_config(sys.argv[1])
rare = any("rare" in x.split("_") for x in cfg["conditions"])
print("fit" if rare and not basis_exists(cfg, cfg.get_path("rare.basis")) else ("check" if rare else "none"))
PY
)
  [[ "$need" == none ]] && continue
  if [[ "$need" == fit ]]; then
    echo "[stage] fitting RaReCache's basis for $c on this pod's GPU"
    HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 python -m kvroute.translate.rare --config "$c" \
      >> "/workspace/deploy/rare_${STUDY}.log" 2>&1 || { tail -20 "/workspace/deploy/rare_${STUDY}.log"; exit 1; }
  fi
  echo "[stage] RaReCache fidelity check for $c (paper: 0.87 between layers, 0.86-0.97 per layer vs the shared set)"
  HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 python -m kvroute.translate.rare --config "$c" --check \
    >> "/workspace/deploy/rare_${STUDY}.log" 2>&1 || echo "[stage] WARNING: the check failed; see the log"
  grep -v '^\[' "/workspace/deploy/rare_${STUDY}.log" | grep 'overlap' | tail -2
done
POD
echo "OK: the shared volume is staged (translator, deploy artifacts, hf, bench); deploy pod 0 with smoke next"
