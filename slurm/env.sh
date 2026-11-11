# Sourced by every sbatch script. Edit these four lines for your cluster, nothing else.
export KVROUTE_ENV="${KVROUTE_ENV:-$HOME/.venvs/kvroute}"
export HF_HOME="${HF_HOME:-$SCRATCH/hf}"          # must match setup_cluster.sh
KVROUTE_MODULES="${KVROUTE_MODULES:-}"            # e.g. "cuda/12.4"
KVROUTE_REPO="${KVROUTE_REPO:-$SLURM_SUBMIT_DIR}"

[[ -n "$KVROUTE_MODULES" ]] && module load ${KVROUTE_MODULES}
cd "$KVROUTE_REPO"
source "$KVROUTE_ENV/bin/activate"

# Everything was staged by stage_models.sh. Offline makes a missing file fail in seconds
# instead of hanging on a network call a compute node cannot make.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
