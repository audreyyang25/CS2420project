#!/usr/bin/env bash
# Environment setup for a Slurm HPC cluster. Run ONCE, on a LOGIN node (needs internet, no root).
# Models are staged separately by stage_models.sh -- keep the two apart, because compute nodes
# on most clusters have no outbound network.
#
#   HF_HOME=/scratch/$USER/hf bash setup_cluster.sh
#
# Override anything via the environment:
#   KVROUTE_ENV   where the venv goes          (default ~/.venvs/kvroute)
#   KVROUTE_UV_CACHE  uv's download cache      (default: beside the venv)
#   KVROUTE_MODULES  modules to load first     (e.g. "cuda/12.4 gcc/12")
set -euo pipefail
cd "$(dirname "$0")"

# ---- HF_HOME must be real scratch, never the home quota ------------------------------------
# The three checkpoints are ~93 GB. A typical home allocation is 20-50 GB, and filling it does
# not fail cleanly -- it wedges your account. So refuse to guess.
if [[ -z "${HF_HOME:-}" ]]; then
  for v in "${SCRATCH:-}" "${WORK:-}" "${PROJECT:-}"; do
    [[ -n "$v" && -d "$v" ]] && { export HF_HOME="$v/hf"; break; }
  done
fi
: "${HF_HOME:?set HF_HOME to a scratch/project path with >=150 GB free (NOT \$HOME: the models are ~93 GB)}"
case "$HF_HOME" in
  "$HOME"/*) echo "REFUSING: HF_HOME is inside \$HOME ($HF_HOME). The models are ~93 GB." >&2; exit 1;;
esac
mkdir -p "$HF_HOME"

KVROUTE_ENV="${KVROUTE_ENV:-$HOME/.venvs/kvroute}"
[[ -n "${KVROUTE_MODULES:-}" ]] && module load ${KVROUTE_MODULES}

# ---- venv, no root ---------------------------------------------------------------------------
command -v uv >/dev/null || python3 -m pip install -q --user -U uv
export PATH="$HOME/.local/bin:$PATH"
# uv's cache goes beside the venv. On a Runpod pod (2026-11-30) it defaulted to /workspace/.cache/uv,
# on the network volume, which refuses chmod: unpacking a wheel there failed with "failed to set
# permissions ... Operation not permitted". The venv's own disk accepts it (CLAUDE.md puts the venv
# on /root on a pod), and one filesystem lets uv hardlink instead of copy. KVROUTE_UV_CACHE overrides.
export UV_CACHE_DIR="${KVROUTE_UV_CACHE:-$(dirname "$KVROUTE_ENV")/.uv-cache}"
uv venv -q --python 3.12 "$KVROUTE_ENV"
# shellcheck disable=SC1091
source "$KVROUTE_ENV/bin/activate"
# compressed-tensors: transformers needs it to load the FP8 70B (vllm pulls it in too; named so it
# survives a vllm-free install)
# Pinned (pod-constraints.txt) on Linux x86_64, so a pod gets the versions the CPU suite was run
# against, not whatever PyPI serves that day. NOT quiet: it downloads ~4.3 GB (torch + CUDA
# libraries), and with -q a slow download and a true hang both look like a blank screen for minutes
# (2026-11-28: three pods were misjudged that way). Progress bars on a pod are the point.
CONSTRAINTS=()
[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 && -f pod-constraints.txt ]] && CONSTRAINTS=(-c pod-constraints.txt)
echo "[setup] installing ~4.3 GB of packages${CONSTRAINTS:+ (pinned: pod-constraints.txt)} -- progress below"
uv pip install ${CONSTRAINTS[@]+"${CONSTRAINTS[@]}"} vllm compressed-tensors hf_transfer datasets pandas matplotlib scipy scikit-learn requests pytest
uv pip install -q -e third_party_kvtransfer
uv pip install -q -e '.[dev]'

python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__)
print("CUDA visible here:", torch.cuda.is_available(), "(False on a login node is expected)")
PY

cat <<MSG

Environment ready.
  venv      $KVROUTE_ENV
  HF_HOME   $HF_HOME

Add both to every batch script (slurm/*.sbatch already do):
  export HF_HOME=$HF_HOME
  source $KVROUTE_ENV/bin/activate

Next, still on this login node:
  HF_TOKEN=... HF_HOME=$HF_HOME bash stage_models.sh
MSG
