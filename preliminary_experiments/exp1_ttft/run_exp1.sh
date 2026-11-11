#!/usr/bin/env bash
# Exp 1: serve one model at a time with vLLM (prefix caching on), benchmark, shut down.
# Usage: bash exp1_ttft/run_exp1.sh small|large|both [--smoke]
set -euo pipefail
cd "$(dirname "$0")/../.."
source /root/venv/bin/activate
export HF_HOME=/workspace/hf
WHICH="${1:-both}"
SMOKE="${2:-}"
PORT=8000
MAXLEN=34816
mkdir -p results/logs

serve_and_bench () {
  local model="$1" tag="$2" quant="$3"
  echo "=== $tag: $model ($quant)"
  vllm serve "$model" --port $PORT --max-model-len $MAXLEN --gpu-memory-utilization 0.90 \
    --enable-prefix-caching --enable-prompt-tokens-details --seed 0 \
    > "results/logs/vllm_${tag}.log" 2>&1 &
  local pid=$!
  trap "kill $pid 2>/dev/null || true" EXIT
  for i in $(seq 1 180); do
    if curl -sf localhost:$PORT/health >/dev/null; then break; fi
    if ! kill -0 $pid 2>/dev/null; then echo "vLLM died; see results/logs/vllm_${tag}.log"; tail -40 "results/logs/vllm_${tag}.log"; exit 1; fi
    sleep 10
  done
  curl -sf localhost:$PORT/health >/dev/null || { echo "vLLM never became healthy"; exit 1; }
  grep -iE "chunked|max_num_batched_tokens|prefix" "results/logs/vllm_${tag}.log" | head -5 || true
  python exp1_ttft/bench_ttft.py --model "$model" --tag "$tag" --port $PORT --max-model-len $MAXLEN \
    --quantization "$quant" $SMOKE
  kill $pid; wait $pid 2>/dev/null || true
  trap - EXIT
}

if [[ "$WHICH" == small || "$WHICH" == both ]]; then serve_and_bench meta-llama/Llama-3.1-8B-Instruct small bf16; fi
if [[ "$WHICH" == large || "$WHICH" == both ]]; then serve_and_bench RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8 large fp8; fi
