# Exp 3 full run on the pod: fit (k by KL), stop unless k = 8, then eval (300 test conversations) and timing.
set -euo pipefail
source /root/venv/bin/activate
export HF_HOME=/workspace/hf
cd /workspace/proj/preliminary_experiments/exp3_kv_translate
python fit_mapper.py > ../../results/logs/exp3_fit.log 2>&1
python -c "import json; k=json.load(open(\"../../results/exp3_fit_summary.json\"))[\"best_k\"]; print(\"best_k\", k); assert k == 8, k"
python eval_quality.py --n 300 > ../../results/logs/exp3_eval.log 2>&1
python timing.py > ../../results/logs/exp3_timing.log 2>&1
echo ALL-DONE
