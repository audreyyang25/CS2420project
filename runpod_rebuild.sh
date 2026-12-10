#!/usr/bin/env bash
# The KV rebuild study on one pod, unattended: how much of a translated cache the target should
# recompute (hybrid_N) and which part (recompute_S), 3B -> 8B, on ConvFinQA and on CoQA / QuAC.
# Configs: labels_recompute_{convfinqa,convqa}; with STUDY=evidence, labels_evidence_{convfinqa,convqa}
# (annotated evidence vs. recency vs. random, same budget). Pod setup: CLAUDE.md > "Pods: code and venv on /root".
#
#   tmux new -s rebuild
#   bash runpod_rebuild.sh          # resumable: rerun the same command; records on disk are skipped
#
# Steps (each one's full output in logs/rb_<step>.log; progress in logs/runpod_rebuild.log):
#   preflight   the translator and the data are there, and runpodctl can see this pod (it must, to
#               stop it). A missing input stops the run here, in seconds.
#   cpu_tests   the CPU suite on this environment
#   smoke       5 ConvFinQA dev conversations, short decodes, every condition: the real tokenizer's
#               segment boundaries, the translator, the scorer. Records per condition go to the log.
#   convfinqa   labels_recompute_convfinqa, src rollout, dev, LIMIT_CFQ conversations
#   convqa      labels_recompute_convqa, src rollout, dev, LIMIT_CQA conversations per benchmark
#   report      python -m kvroute.labels.rebuild over both -> kvroute/data/recompute/rebuild.{csv,json}
# A failed study does not stop the other one or the report.
#
# Knobs (environment):
#   STUDY      recompute (Ben's 2026-11-30 study), evidence, retrieved (BM25), or rare / rare20
#              (RaReCache's selector at 64 tokens / 20% of the history: fits its basis first, which
#              needs the calibration texts: stage with STAGE_CALIB=1)   default recompute
#              (rare20 also fits and runs the learned evidence ranker, predict/evidence_model.py)
#              rare20_onepass: the same 20% selectors with the rebuild in one forward pass, for
#              a fair TTFT (run with LIMIT_CFQ=20 LIMIT_CQA=10)
#              attn05 / attn20: the 3B probe's selector (recompute_attn) against recency and the trees at
#              5% / 20% of the history; fits the evidence model and the attn ranker first if missing
#              split20 (predictor #8): one 20% budget split between the special tokens, recency and
#              the learned ranker (recompute_split<P>), against tail and predicted; fits the ranker
#              test05 / test20: the FINAL numbers, on the test split: recency, the trees, RaReCache and the
#              3B's attention at 5% / 20% (plus the evidence at 5%, split25 at 20%); fits whatever is
#              missing (the trees, the attn ranker, RaReCache's basis: stage with STAGE_CALIB=1 if it is
#              not under the translator). Run each once. LIMIT_CFQ / LIMIT_CQA apply to test there.
#              sweep02 / sweep05 / sweep10 / sweep20: the budget sweep on DEV, every deployable selector
#              (recency, the trees, RaReCache, the 3B's attention, the cross-encoder in the trees) at 2 / 5 /
#              10 / 20% of the history, selection inside TTFT; fits whatever is missing (as test*, plus
#              predict/xenc_ranker.py's cross-encoder, fitted to kvroute/data/predict/xenc/: stage its encoders with stage_models.sh)
#   SPLIT      the split the labels run on              default test for test*, dev otherwise
#   LIMIT_CFQ  ConvFinQA dev conversations              default 60
#   LIMIT_CQA  CoQA and QuAC dev conversations, each    default 30
#   STOP_POD   1 = stop this pod when the script exits  default 1 on Runpod. Stopping releases the
#              GPU and keeps /workspace, so a rerun resumes.
#   HOLD_MIN   after a successful run, minutes before the stop, to copy results off   default 20
#   MAX_HOURS  stop the pod after this many hours whatever happens (a hang, a stuck step), so an
#              unattended pod cannot bill all night   default 8; 0 = off
#   `touch logs/KEEP_POD` keeps the pod up past either stop (it then bills until you stop it).
#
# Outputs go to kvroute/data/recompute/; on Runpod the script links it into /workspace so it survives the
# stop. stop_pod is also in archive/router/scripts/runpod_{gap_probe,queue}.sh and runpod_fulldev.sh.
set -uo pipefail
cd "$(dirname "$0")"
# On a Runpod pod, the layout CLAUDE.md asks for ("Pods: code and venv on /root") is made here where it
# is missing: models in $WORKSPACE/hf, translators from $WORKSPACE/kv/translators, records and logs in
# $WORKSPACE/results so they survive a stop. 2026-12-02: a run started without the links and without
# HF_HOME failed its preflight, and the stop that followed wiped the container disk (code, venv).
# Nothing that exists is replaced. WORKSPACE overrides /workspace (tests).
WORKSPACE="${WORKSPACE:-/workspace}"
SETUP_NOTES=()
if [[ -n "${RUNPOD_POD_ID:-}" && -d "$WORKSPACE" ]]; then
  if [[ -z "${HF_HOME:-}" && -d "$WORKSPACE/hf" ]]; then
    export HF_HOME="$WORKSPACE/hf"; SETUP_NOTES+=("HF_HOME was unset: using $HF_HOME")
  fi
  if [[ ! -e kvroute/data/translators && -d "$WORKSPACE/kv/translators" ]]; then
    ln -s "$WORKSPACE/kv/translators" kvroute/data/translators
    SETUP_NOTES+=("linked kvroute/data/translators -> $WORKSPACE/kv/translators")
  fi
  mkdir -p "$WORKSPACE/results/recompute" "$WORKSPACE/results/logs"
  for spec in "kvroute/data/recompute:$WORKSPACE/results/recompute" "logs:$WORKSPACE/results/logs"; do
    if [[ ! -e "${spec%%:*}" ]]; then
      ln -s "${spec#*:}" "${spec%%:*}"; SETUP_NOTES+=("linked ${spec%%:*} -> ${spec#*:}")
    fi
  done
fi
mkdir -p logs
exec > >(tee -a logs/runpod_rebuild.log) 2>&1
for note in "${SETUP_NOTES[@]+"${SETUP_NOTES[@]}"}"; do echo "[rb] $note"; done

STUDY="${STUDY:-recompute}"
case "$STUDY" in recompute) REPORT=rebuild ;; evidence|retrieved|rare|rare20|rare20_onepass|attn05|attn20|split20|test05|test20|sweep02|sweep05|sweep10|sweep20) REPORT=$STUDY ;;
  *) echo "[rb] STUDY must be recompute, evidence, retrieved, rare, rare20, rare20_onepass, attn05, attn20, split20, test05, test20 or sweep02/05/10/20"; exit 1 ;; esac
SPLIT="${SPLIT:-$([[ "$STUDY" == test* ]] && echo test || echo dev)}"
LIMIT_CFQ="${LIMIT_CFQ:-60}"
LIMIT_CQA="${LIMIT_CQA:-30}"
HOLD_MIN="${HOLD_MIN:-20}"
MAX_HOURS="${MAX_HOURS:-8}"
STOP_POD="${STOP_POD:-$([[ -n "${RUNPOD_POD_ID:-}" ]] && echo 1 || echo 0)}"
OUT=kvroute/data/recompute
TRANSLATOR=kvroute/data/translators/primary_ridge_k8
export HF_HUB_OFFLINE=1

step() {
  local name=$1; shift
  echo "[rb] $(date '+%F %T')  start  $name"
  if "$@" >"logs/rb_$name.log" 2>&1; then
    echo "[rb] $(date '+%F %T')  done   $name"
  else
    local rc=$?
    echo "[rb] $(date '+%F %T')  FAILED $name (exit $rc) -- see logs/rb_$name.log"
    return "$rc"
  fi
}

stop_pod() {
  [[ "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" ]] || return 0
  if [[ -e logs/KEEP_POD ]]; then
    echo "[rb] $(date '+%F %T')  logs/KEEP_POD exists: NOT stopping. The pod bills until you stop it."
    return 0
  fi
  echo "[rb] $(date '+%F %T')  stopping pod $RUNPOD_POD_ID (STOP_POD=1; /workspace is kept)"
  sync
  runpodctl pod stop "$RUNPOD_POD_ID" 2>/dev/null ||        # runpodctl v3
    runpodctl stop pod "$RUNPOD_POD_ID" 2>/dev/null ||      # runpodctl v1
    { [[ -n "${RUNPOD_API_KEY:-}" ]] &&
      curl -fsS -X POST "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" \
        -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
        -d '{"action":"stop"}' >/dev/null; } ||
    echo "[rb] WARNING: could not stop the pod -- it is still billing; stop it from the console"
}
on_exit() {  # the backstop timer dies with this run, so it can never stop a later one
  [[ -n "${WATCHDOG:-}" ]] && kill "$WATCHDOG" 2>/dev/null
  stop_pod
}
trap on_exit EXIT

# logs/ lives on /workspace, so a KEEP_POD from an earlier run on the same volume survives into this
# one and would keep the pod up all night unnoticed (2026-11-30: the pilot's). It is only meant for
# the run that is going on, so it is cleared at the start.
if [[ -e logs/KEEP_POD ]]; then
  rm -f logs/KEEP_POD
  echo "[rb] removed a logs/KEEP_POD left by an earlier run (touch it again during this run's hold to keep the pod)"
fi

preflight() {
  local ok=1
  [[ -f "$TRANSLATOR/ridge.json" ]] ||
    { echo "[rb] missing the 3B -> 8B translator: $TRANSLATOR/ridge.json"; ok=0; }
  [[ -f kvroute/data/bench/convfinqa/raw/data/train.json ]] ||
    { echo "[rb] ConvFinQA is not staged: STAGE_70B=0 STAGE_CALIB=0 bash stage_models.sh"; ok=0; }
  for b in coqa quac; do
    [[ -n "$(find "kvroute/data/bench/$b" -name '*.parquet' -print -quit 2>/dev/null)" ]] ||
      { echo "[rb] $b is not staged: STAGE_70B=0 STAGE_CALIB=0 bash stage_models.sh"; ok=0; }
  done
  if [[ ( "$STUDY" == rare* || "$STUDY" == test* || "$STUDY" == sweep* ) && ! -f "$TRANSLATOR/rare/rare_basis.safetensors" &&
        ! -f kvroute/data/calib/ultrachat_train_sft_chat.jsonl ]]; then
    echo "[rb] RaReCache's basis needs the calibration texts: STAGE_70B=0 STAGE_CALIB=1 bash stage_models.sh"; ok=0
  fi
  # every model file read back (2026-11-30: empty files on /workspace passed staging, then failed here)
  python -m kvroute.check_staged llama-3.2-3b llama-3.1-8b || ok=0
  mkdir -p "$OUT"
  if [[ -n "${RUNPOD_POD_ID:-}" ]]; then  # records and logs must outlive the stop
    for d in "$OUT" logs; do
      case "$(realpath -m "$d")" in
        "$(realpath -m "$WORKSPACE")"/*) ;;
        *) echo "[rb] $d is on the container disk, which the stop at the end wipes: link it into $WORKSPACE"; ok=0 ;;
      esac
    done
  fi
  if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    if runpodctl pod get "$RUNPOD_POD_ID" >/dev/null 2>&1 || runpodctl get pod "$RUNPOD_POD_ID" >/dev/null 2>&1; then
      echo "[rb] runpodctl can see this pod, so the stop at the end should work"
    else
      # 2026-11-30: runpodctl 1.14 on the pod answered 401 here, yet the stop at the end appeared to
      # go through (the log ends at "stopping pod" with no failure after it). Reading the pod and
      # stopping it may need different permissions. Not yet confirmed either way.
      echo "[rb] WARNING: runpodctl cannot read this pod; the automatic stop may still work, but check the console after the run"
    fi
  fi
  [[ "$ok" == 1 ]]
}

echo "[rb] $(date '+%F %T')  begin  sha=$(git rev-parse --short HEAD) STUDY=$STUDY SPLIT=$SPLIT LIMIT_CFQ=$LIMIT_CFQ LIMIT_CQA=$LIMIT_CQA STOP_POD=$STOP_POD HOLD_MIN=$HOLD_MIN MAX_HOURS=$MAX_HOURS"
[[ -n "$(git status --porcelain --untracked-files=no)" ]] &&
  echo "[rb] WARNING: working tree is dirty; every record will say git_dirty: true"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
if ! preflight; then
  # Seconds after the start, so whoever started it is at the terminal: leave the pod up to fix and
  # rerun. A stop here would wipe the container disk -- the code and the venv (2026-12-02).
  echo "[rb] preflight failed -- nothing was run. The pod is NOT stopped: fix the lines above and rerun,"
  echo "[rb] or stop the pod from the console."
  trap - EXIT
  exit 1
fi

if [[ "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" && "$MAX_HOURS" != 0 ]]; then
  # The backstop: whatever the steps do, the pod stops after MAX_HOURS. Started only once the run
  # really starts, and killed when it exits (on_exit), so a timer from a failed run never lingers.
  # Cancelled with TERM, it takes its own `sleep` down too: an orphaned sleep could not stop the pod,
  # but it would hold the log's pipe open for hours.
  (
    trap 'kill "$nap" 2>/dev/null; exit 0' TERM
    sleep $((MAX_HOURS * 3600)) >/dev/null 2>&1 &
    nap=$!
    wait "$nap" || exit 0
    echo "[rb] $(date '+%F %T')  MAX_HOURS=$MAX_HOURS reached"
    stop_pod
  ) &
  WATCHDOG=$!
fi

step cpu_tests env CUDA_VISIBLE_DEVICES="" python -m pytest -q || {
  echo "[rb] CPU tests fail on this environment -- fix that first; nothing else was run"
  exit 1
}

if [[ "$STUDY" == rare* || "$STUDY" == test* || "$STUDY" == sweep* ]]; then  # RaReCache's basis, once per map, then the paper's two properties
  if [[ ! -f kvroute/data/translators/primary_ridge_k8/rare/rare_basis.safetensors ]]; then
    step rare_basis python -m kvroute.translate.rare --config "labels_${STUDY}_convfinqa" ||
      { echo "[rb] the RaReCache basis failed -- nothing else was run"; exit 1; }
  fi
  step rare_check python -m kvroute.translate.rare --config "labels_${STUDY}_convfinqa" --check ||
    echo "[rb] WARNING: the RaReCache fidelity check failed (logs/rb_rare_check.log); the study runs anyway"
  cat logs/rb_rare_check.log | grep -v '^\[' | tail -3
fi
if [[ "$STUDY" == rare20* || "$STUDY" == split* || "$STUDY" == test* || "$STUDY" == sweep* ]]; then  # the learned evidence ranker: fit here (sklearn pickles do not travel)
  if [[ ! -f kvroute/data/predict/evidence_model.pkl ]]; then
    step evidence_model python -m kvroute.predict.evidence_model fit ||
      { echo "[rb] fitting the evidence model failed -- nothing else was run"; exit 1; }
  fi
  step evidence_model_eval python -m kvroute.predict.evidence_model eval --split dev --out "$OUT/evidence_model_dev" ||
    echo "[rb] WARNING: the evidence model's offline report failed (logs/rb_evidence_model_eval.log)"
fi
if [[ "$STUDY" == attn* || "$STUDY" == test* || "$STUDY" == sweep* ]]; then  # recompute_predicted's trees, and recompute_attn's ranker from the 3B's own reading
  if [[ ! -f kvroute/data/predict/evidence_model.pkl ]]; then
    step evidence_model python -m kvroute.predict.evidence_model fit ||
      { echo "[rb] the evidence model did not fit -- see logs/rb_evidence_model.log"; exit 1; }
  fi
  if [[ ! -f kvroute/data/predict/attn_ranker.pkl ]]; then
    step attn_features python -m kvroute.predict.evidence_3b extract --split train ||
      { echo "[rb] the 3B train features failed -- see logs/rb_attn_features.log"; exit 1; }
    step attn_ranker python -m kvroute.predict.attn_ranker fit ||
      { echo "[rb] the attn ranker did not fit -- see logs/rb_attn_ranker.log"; exit 1; }
  fi
fi
if [[ "$STUDY" == sweep* && ! -f kvroute/data/predict/xenc/xenc_ranker.pkl ]]; then  # recompute_xenc's ranker (our XencRanker, xenc_ranker.DEFAULT_PATH)
  step xenc_ranker python -m kvroute.predict.xenc_ranker fit ||
    { echo "[rb] the xenc ranker did not fit (are its encoders staged?) -- see logs/rb_xenc_ranker.log"; exit 1; }
fi
smoke() {  # --dry-run: 5 conversations, 64-token decodes, a .dryrun file that the report skips
  python -m kvroute.labels.run --config "labels_${STUDY}_convfinqa" --rollout src --split dev --dry-run
}
step smoke smoke || { echo "[rb] the smoke run failed -- see logs/rb_smoke.log; nothing else was run"; exit 1; }
STUDY="$STUDY" python - <<'PY' || { echo "[rb] stopping: the smoke check failed"; exit 1; }
import collections, glob, json, os
from kvroute.config import load_config
seen = collections.Counter()
for p in glob.glob(f"kvroute/data/recompute/labels_{os.environ['STUDY']}_convfinqa.src*.dryrun.jsonl"):
    for line in open(p, encoding="utf-8"):
        o = json.loads(line)
        if "_meta" not in o:
            seen[o["condition"]] += 1
print("[rb] smoke records per condition:", dict(sorted(seen.items())))
missing = [c for c in load_config(f"labels_{os.environ['STUDY']}_convfinqa")["conditions"] if c not in seen]
if missing:
    print("[rb] not recorded in the smoke run (skipped on every turn; hybrid_N longer than the histories is"
          " expected, anything else is worth a look in logs/rb_smoke.log):", missing)
# attn studies exist to measure recompute_attn: if the smoke run recorded none, every turn was a [skip]
# (alignment, ranker and out-of-memory errors are per-turn skips), so stop before a night of nothing.
if os.environ["STUDY"].startswith(("attn", "test", "sweep")) and not seen.get("recompute_attn"):
    print("[rb] recompute_attn has no smoke records: every turn was skipped -- see logs/rb_smoke.log")
    raise SystemExit(1)
if os.environ["STUDY"].startswith("sweep") and not seen.get("recompute_xenc"):
    print("[rb] recompute_xenc has no smoke records: every turn was skipped -- see logs/rb_smoke.log")
    raise SystemExit(1)
PY

label() { python -m kvroute.labels.run --config "$1" --rollout src --split "$SPLIT" --limit "$2"; }
ok=1
step convfinqa label "labels_${STUDY}_convfinqa" "$LIMIT_CFQ" || ok=0
step convqa label "labels_${STUDY}_convqa" "$LIMIT_CQA" || ok=0
# quoted: the report globs itself, and skips the smoke run's .dryrun file
if [[ "$STUDY" == evidence ]]; then  # equal-budget rivals of the annotated evidence
  COMPARE=(--compare recompute_decoy:recompute_evidence --compare recompute_recent:recompute_evidence
           --compare recompute_dialogue:recompute_evidence_dialogue
           --compare recompute_decoy_dialogue:recompute_evidence_dialogue)
elif [[ "$STUDY" == rare* ]]; then  # their selector against ours at one budget, and the ceiling
  COMPARE=(--compare recompute_retrieved:recompute_rare --compare recompute_rare:recompute_evidence
           --compare recompute_dialogue:recompute_rare_dialogue)
  if [[ "$STUDY" == rare ]]; then
    COMPARE+=(--compare hybrid_64:recompute_rare --compare recompute_retrieved_dialogue:recompute_rare_dialogue)
  else  # rare20 also runs the learned evidence ranker
    COMPARE+=(--compare recompute_tail:recompute_rare --compare recompute_tail:recompute_predicted
              --compare recompute_retrieved:recompute_predicted --compare recompute_rare:recompute_predicted
              --compare recompute_predicted:recompute_evidence
              --compare recompute_rare_dialogue:recompute_predicted_dialogue)
  fi
elif [[ "$STUDY" == split* ]]; then  # the split budget against all-recency and all-ranker (predictor #8)
  COMPARE=(--compare recompute_tail:recompute_split0 --compare recompute_tail:recompute_split25
           --compare recompute_tail:recompute_split50 --compare recompute_predicted:recompute_split0
           --compare recompute_predicted:recompute_split25 --compare recompute_predicted:recompute_split50
           --compare recompute_tail:recompute_predicted --compare translated:recompute_special)
elif [[ "$STUDY" == retrieved ]]; then  # BM25's choice against recency at 64 tokens, and the oracle
  COMPARE=(--compare hybrid_64:recompute_retrieved --compare translated:recompute_retrieved
           --compare recompute_retrieved:recompute_evidence
           --compare recompute_dialogue:recompute_retrieved_dialogue)
elif [[ "$STUDY" == attn* ]]; then  # the 3B probe against recency, the trees and the translation alone
  COMPARE=(--compare recompute_tail:recompute_attn --compare recompute_predicted:recompute_attn
           --compare translated:recompute_attn --compare recompute_tail:recompute_predicted)
  [[ "$STUDY" == attn05 ]] && COMPARE+=(--compare recompute_attn:recompute_evidence)
elif [[ "$STUDY" == sweep* ]]; then  # every deployable selector at one budget, paired by turn
  COMPARE=(--compare recompute_tail:recompute_predicted --compare recompute_tail:recompute_rare
           --compare recompute_tail:recompute_attn --compare recompute_tail:recompute_xenc
           --compare recompute_rare:recompute_predicted --compare recompute_rare:recompute_attn
           --compare recompute_rare:recompute_xenc --compare recompute_predicted:recompute_xenc
           --compare recompute_predicted:recompute_attn --compare translated:recompute_tail)
elif [[ "$STUDY" == test* ]]; then  # the final head-to-head: every deployable selector, paired by turn
  COMPARE=(--compare recompute_tail:recompute_predicted --compare recompute_tail:recompute_rare
           --compare recompute_tail:recompute_attn --compare recompute_rare:recompute_predicted
           --compare recompute_rare:recompute_attn --compare recompute_predicted:recompute_attn
           --compare translated:recompute_tail)
  [[ "$STUDY" == test05 ]] && COMPARE+=(--compare recompute_attn:recompute_evidence
                                        --compare recompute_predicted:recompute_evidence)
  [[ "$STUDY" == test20 ]] && COMPARE+=(--compare recompute_tail:recompute_split25
                                        --compare recompute_predicted:recompute_split25)
else  # as RESULTS.md's 2026-11-30 rebuild report
  COMPARE=(--compare translated:hybrid_64 --compare translated:hybrid_128 --compare translated:recompute_special
           --compare recompute_system:hybrid_16 --compare recompute_questions:recompute_answers
           --compare recompute_system:recompute_dialogue --compare translated:recompute_pretext)
fi
step report python -m kvroute.labels.rebuild "$OUT/labels_${STUDY}_*.src*.jsonl" --out "$OUT/$REPORT" \
  "${COMPARE[@]}" || ok=0
echo "[rb] ---------------- the $REPORT report (also in $OUT/$REPORT.{csv,json}) ----------------"
cat logs/rb_report.log

echo "[rb] $(date '+%F %T')  end  (all steps ok: $ok)"
if [[ "$ok" == 1 && "$STOP_POD" == 1 && -n "${RUNPOD_POD_ID:-}" && "$HOLD_MIN" -gt 0 ]]; then
  echo "[rb] The pod stops in $HOLD_MIN min. Copy the results off now, e.g.:"
  echo "[rb]     tar czf /workspace/rebuild_results.tgz -C /workspace/results .   (then download it)"
  echo "[rb]   or keep it up:  touch logs/KEEP_POD   (it then bills until you stop it)"
  sleep $((HOLD_MIN * 60))
fi
[[ "$ok" == 1 ]]
