#!/usr/bin/env bash
# From the Mac: poll every POLL_S seconds, mirror every reachable pod's results home each time.
#   PODS="host1:port1 host2:port2 ..." bash fulldev_poll.sh      (pod k = shard k)
# Exits when every shard is DONE (end line, all steps ok: 1) or FAILED (end line, ok: 0); status 1 if any failed.
set -uo pipefail
POLL_S="${POLL_S:-600}"; DEST="${DEST:-$HOME/fulldev_results}"

# latest_run: stdin = the pod's whole log (appended across reruns); prints only what follows the LAST begin line.
latest_run() { awk '/\] .*  begin  /{n=0} {buf[++n]=$0} END{for(i=1;i<=n;i++) print buf[i]}'; }
# classify_log: stdin = the whole log; prints DONE | FAILED | RUNNING from the latest run's end line only.
classify_log() {
  local end
  end=$(latest_run | grep -h '\] .*  end  ' | tail -1)
  if [[ -z "$end" ]]; then echo RUNNING
  elif grep -q 'all steps ok: 1' <<< "$end"; then echo DONE
  else echo FAILED; fi
}
[[ "${1:-}" == --source-only ]] && return 0 2>/dev/null

mkdir -p "$DEST"
read -ra PODS <<< "${PODS:?set PODS}"
LOG=/workspace/results/logs/runpod_fulldev.log
STATE=(); PRINTED=()
while true; do
  for k in "${!PODS[@]}"; do
    [[ "${STATE[$k]:-}" == DONE || "${STATE[$k]:-}" == FAILED ]] && continue
    IFS=: read -r host port <<< "${PODS[$k]}"
    SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -p "$port" -i "$HOME/.ssh/id_rsa" "root@$host")
    if ! log=$("${SSH[@]}" "cat $LOG" 2>/dev/null); then
      echo "$(date -u +%H:%MZ) !! shard $k UNREACHABLE"; continue
    fi
    mkdir -p "$DEST/shard$k"
    rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20 -p $port -i $HOME/.ssh/id_rsa" \
      "root@$host:/workspace/results/" "$DEST/shard$k/" || echo "$(date -u +%H:%MZ) !! shard $k rsync failed"
    st=$(classify_log <<< "$log")
    echo "$(date -u +%H:%MZ) shard $k: $st | $(tail -1 <<< "$log")"
    fl=$(latest_run <<< "$log" | grep 'FAILED')
    nf=$(grep -c . <<< "$fl")
    p=${PRINTED[$k]:-0}; (( nf < p )) && p=0
    (( nf > p )) && tail -n +$((p + 1)) <<< "$fl" | sed 's/^/!! /'
    PRINTED[$k]=$nf
    [[ "$st" != RUNNING ]] && STATE[$k]=$st
  done
  pending=0; failed=""; done_=""
  for k in "${!PODS[@]}"; do
    case "${STATE[$k]:-}" in DONE) done_="$done_ $k";; FAILED) failed="$failed $k";; *) pending=1;; esac
  done
  if (( pending == 0 )); then
    echo "summary: done shards:${done_:- none}; failed shards:${failed:- none}"
    [[ -z "$failed" ]]; exit $?
  fi
  sleep "$POLL_S"
done
