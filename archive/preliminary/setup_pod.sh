#!/usr/bin/env bash
# One-time pod setup for the preliminary experiments (exp1-3). Run from the project root on the pod:
#   HF_TOKEN=... bash archive/preliminary/setup_pod.sh
set -euo pipefail
export HF_HOME=/workspace/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
nvidia-smi
# Ubuntu 24.04 blocks system pip (PEP 668): use a venv on the local container disk (faster than /workspace)
python -m pip install -q --break-system-packages -U uv
uv venv -q --python 3.12 /root/venv
source /root/venv/bin/activate
uv pip install -q vllm hf_transfer datasets pandas matplotlib scipy scikit-learn requests pytest
uv pip install -q -e third_party_kvtransfer
python - <<'EOF'
import torch, transformers, vllm
print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__, "vllm", vllm.__version__)
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30, "GiB")
EOF
: "${HF_TOKEN:?set HF_TOKEN}"
for m in meta-llama/Llama-3.1-8B-Instruct meta-llama/Llama-3.2-3B-Instruct RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8; do
  hf download "$m" --exclude "original/*" >/dev/null &
done
wait
du -sh $HF_HOME
