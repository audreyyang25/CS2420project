#!/usr/bin/env bash
# Fit every model the full-dev run needs, once, on the laptop, and pack them with a manifest
# (spec D7). Run from a clean tree of fulldev-selectors. Needs the 3B train features in
# kvroute/data/evidence_3b/train (extracted 2026-12-02) and the staged benchmarks.
#
#   bash fit_fulldev_models.sh        # -> fulldev_models.tgz (copy it to every pod)
#   SKIP_ATTN=1 bash fit_fulldev_models.sh   # fulltest: no attn ranker (it needs the 3B train features)
# For fulltest, prefer the 2026-12-04 archive itself (Katherine's fulldev_models.tgz): the same fitted
# models as the dev run, so test checks exactly what dev chose. Refit only if it is unavailable.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"   # a venv matching pod-constraints.txt: scikit-learn pickles must load on the pods
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"   # the first run downloads bge-small and MiniLM
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty tree: commit first"; exit 1; }
P=kvroute/data/predict
mkdir -p "$P" logs
echo "[fit] $(date '+%F %T') evidence model (Audrey's trees)"
"$PY" -m kvroute.predict.evidence_model fit > logs/fit_evidence_model.log 2>&1
if [[ "${SKIP_ATTN:-0}" != 1 ]]; then
  echo "[fit] $(date '+%F %T') attn ranker (from the 3B train features)"
  "$PY" -m kvroute.predict.attn_ranker fit > logs/fit_attn_ranker.log 2>&1
fi
echo "[fit] $(date '+%F %T') xenc ranker (fine-tunes on part A, trees on part B)"
"$PY" -m kvroute.predict.xenc_ranker fit > logs/fit_xenc_ranker.log 2>&1
# xenc/ holds the trees pickle, each benchmark's fine-tuned cross-encoder and dense/ (bge-small: the pods are offline)
ATTN=attn_ranker.pkl; [[ "${SKIP_ATTN:-0}" == 1 ]] && ATTN=
FILES=$(cd "$P" && find evidence_model.pkl $ATTN xenc -type f | sort)
"$PY" -m kvroute.manifest write "$P" "$P/MANIFEST.json" $FILES
# no ._* AppleDouble entries from macOS tar (they would fail the manifest and litter the pod)
export COPYFILE_DISABLE=1
tar czf fulldev_models.tgz -C . "$P/MANIFEST.json" $(for f in $FILES; do echo "$P/$f"; done)
ls -la fulldev_models.tgz && tail -2 logs/fit_*.log
