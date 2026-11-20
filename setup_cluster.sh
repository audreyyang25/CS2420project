#!/usr/bin/env bash
# Environment setup for a Slurm HPC cluster. Run ONCE, on a LOGIN node (needs internet, no root).
# Models are staged separately by stage_models.sh -- keep the two apart, because compute nodes
# on most clusters have no outbound network.
#
#   HF_HOME=/scratch/$USER/hf bash setup_cluster.sh
#
# Override anything via the environment:
#   KVROUTE_ENV   where the venv goes          (default ~/.venvs/kvroute)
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
uv venv -q --python 3.12 "$KVROUTE_ENV"
# shellcheck disable=SC1091
source "$KVROUTE_ENV/bin/activate"
# compressed-tensors: transformers needs it to load the FP8 70B (vllm pulls it in too; named so it
# survives a vllm-free install)
uv pip install -q vllm compressed-tensors hf_transfer datasets pandas matplotlib scipy scikit-learn requests pytest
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
