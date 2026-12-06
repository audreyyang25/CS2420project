#!/usr/bin/env bash
# From the Mac: poll every POLL_S seconds, mirror every reachable pod's results home each time.
#   PODS="host1:port1 host2:port2 ..." bash fulldev_poll.sh      (pod k = shard k)
#   STUDY=fulltest PODS=... bash fulldev_poll.sh                  (results under ~/fulltest_results)
# A shard is DONE (end line, all steps ok: 1), FAILED (end line, ok: 0), LOST (UNREACHABLE for LOST_AFTER
# consecutive polls, default 3, whether or not it was ever reached) or RUNNING. Exits when every shard
# is DONE, FAILED or LOST; status 1 if any failed or was lost.
# A terminal state is not sticky: every reachable pod's latest `begin` line is re-read each poll, and a
# new one (REDEPLOY=1 bash fulldev_deploy.sh ...) puts the shard back to RUNNING. A LOST pod that answers
# again is classified afresh. A redeploy after the poller has exited needs the poller rerun.
# Bash 3.2 (the Mac's /bin/bash): no associative arrays, no mapfile.
set -uo pipefail
STUDY="${STUDY:-fulldev}"
POLL_S="${POLL_S:-600}"; DEST="${DEST:-$HOME/${STUDY}_results}"; LOST_AFTER="${LOST_AFTER:-18}"
# pod k = shard k writes only $RESROOT/shard<k>/ on the shared volume (as fulldev_deploy.sh)
if [[ "$STUDY" == fulldev ]]; then RESROOT=/workspace/results; else RESROOT=/workspace/results/$STUDY; fi
log_path() { echo "$RESROOT/shard$1/logs/runpod_fulldev.log"; }

# latest_run: stdin = the pod's whole log (appended across reruns); prints only what follows the LAST begin line.
latest_run() { awk '/\] .*  begin  /{n=0} {buf[++n]=$0} END{for(i=1;i<=n;i++) print buf[i]}'; }
# latest_begin: stdin = the whole log; prints its last begin line (empty if none).
latest_begin() { grep -h '\] .*  begin  ' | tail -1; }
# classify_log: stdin = the whole log; prints DONE | FAILED | RUNNING from the latest run's end line only.
classify_log() {
  local end
  end=$(latest_run | grep -h '\] .*  end  ' | tail -1)
  if [[ -z "$end" ]]; then echo RUNNING
  elif grep -q 'all steps ok: 1' <<< "$end"; then echo DONE
  else echo FAILED; fi
}

# Per shard k (parallel indexed arrays): STATE, BEGIN (latest begin line seen), UNREACH (consecutive
# unreachable polls), SEEN (reached at least once), PRINTED (FAILED lines already echoed).
STATE=(); BEGIN=(); UNREACH=(); SEEN=(); PRINTED=()

# fetch_log k host port: the pod's log on stdout; non-zero only if the pod cannot be reached (a missing
# log is an empty one). mirror k host port: copy the pod's results home. Both replaced in offline checks.
fetch_log() {
  ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -p "$3" -i "${SSH_KEY:-$HOME/.ssh/id_rsa}" "root@$2" "cat $(log_path "$1") 2>/dev/null; true"
}
mirror() {
  mkdir -p "$DEST/shard$1"
  rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -p $3 -i ${SSH_KEY:-$HOME/.ssh/id_rsa}" \
    "root@$2:$RESROOT/shard$1/" "$DEST/shard$1/" || echo "$(date -u +%H:%MZ) !! shard $1 rsync failed"
}

# poll_shard k host port: one poll of shard k; updates the arrays and prints what changed.
poll_shard() {
  local k=$1 host=$2 port=$3 log st b fl nf p
  if ! log=$(fetch_log "$k" "$host" "$port"); then
    UNREACH[k]=$((${UNREACH[k]:-0} + 1))
    case "${STATE[k]:-}" in
      # DONE / FAILED: the pod stopped itself after its hold, as expected. LOST: already reported.
      DONE | FAILED | LOST) return 0 ;;
    esac
    if (( UNREACH[k] >= LOST_AFTER )); then
      STATE[k]=LOST
      if [[ "${SEEN[k]:-0}" == 1 ]]; then
        echo "$(date -u +%H:%MZ) !! shard $k LOST (unreachable for ${UNREACH[k]} polls while running)"
      else
        echo "$(date -u +%H:%MZ) !! shard $k LOST (never reachable, ${UNREACH[k]} polls)"
      fi
    else
      echo "$(date -u +%H:%MZ) !! shard $k UNREACHABLE (${UNREACH[k]}/$LOST_AFTER)"
    fi
    return 0
  fi
  UNREACH[k]=0; SEEN[k]=1
  b=$(latest_begin <<< "$log")
  if [[ -n "${BEGIN[k]:-}" && "$b" != "${BEGIN[k]}" ]]; then
    echo "$(date -u +%H:%MZ) shard $k: a new run began (was ${STATE[k]:-RUNNING}): $b"
    STATE[k]=RUNNING; PRINTED[k]=0
  fi
  BEGIN[k]=$b
  # the same run, already DONE or FAILED: mirrored at the poll that classified it (the end line is
  # written after the records). A LOST pod that answers again falls through and is classified afresh.
  case "${STATE[k]:-}" in DONE | FAILED) return 0 ;; esac
  mirror "$k" "$host" "$port"
  st=$(classify_log <<< "$log")
  echo "$(date -u +%H:%MZ) shard $k: $st | $(tail -1 <<< "$log")"
  fl=$(latest_run <<< "$log" | grep 'FAILED')
  nf=$(grep -c . <<< "$fl")
  p=${PRINTED[k]:-0}; (( nf < p )) && p=0
  (( nf > p )) && tail -n +$((p + 1)) <<< "$fl" | sed 's/^/!! /'
  PRINTED[k]=$nf
  STATE[k]=$st
}

# summary: when every shard is DONE, FAILED or LOST, prints the summary line, sets ANY_BAD (1 if any
# failed or was lost) and returns 0; otherwise returns 1.
summary() {
  local k pending=0 failed="" lost="" done_=""
  for k in "${!PODS[@]}"; do
    case "${STATE[k]:-}" in
      DONE) done_="$done_ $k" ;; FAILED) failed="$failed $k" ;; LOST) lost="$lost $k" ;; *) pending=1 ;;
    esac
  done
  (( pending == 0 )) || return 1
  echo "summary: done shards:${done_:- none}; failed shards:${failed:- none}; lost shards:${lost:- none}"
  ANY_BAD=0; [[ -z "$failed$lost" ]] || ANY_BAD=1
  return 0
}
[[ "${1:-}" == --source-only ]] && return 0 2>/dev/null

mkdir -p "$DEST"
read -ra PODS <<< "${PODS:?set PODS}"
while true; do
  for k in "${!PODS[@]}"; do
    IFS=: read -r host port <<< "${PODS[$k]}"
    poll_shard "$k" "$host" "$port"
  done
  if summary; then exit "$ANY_BAD"; fi
  sleep "$POLL_S"
done
