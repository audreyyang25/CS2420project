#!/usr/bin/env bash
# From the Mac: one line per pod, every POLL_S seconds, and copy finished shards home.
#   PODS="host1:port1 host2:port2 ..." bash fulldev_poll.sh      (pod k = shard k)
# Exits when every shard has logged "end"; prints a pod's FAILED lines as soon as they appear.
set -uo pipefail
POLL_S="${POLL_S:-600}"; DEST="${DEST:-$HOME/fulldev_results}"; mkdir -p "$DEST"
read -ra PODS <<< "${PODS:?set PODS}"
while true; do
  done_n=0
  for k in "${!PODS[@]}"; do
    IFS=: read -r host port <<< "${PODS[$k]}"
    SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -p "$port" -i "$HOME/.ssh/id_rsa" "root@$host")
    last=$("${SSH[@]}" 'tail -1 /workspace/results/logs/runpod_fulldev.log; grep -h FAILED /workspace/results/logs/runpod_fulldev.log | tail -2' 2>&1)
    echo "$(date -u +%H:%MZ) shard $k: $last"
    if grep -q " end " <<< "$last"; then
      done_n=$((done_n + 1))
      rsync -a -e "ssh -o BatchMode=yes -p $port -i $HOME/.ssh/id_rsa" \
        "root@$host:/workspace/results/" "$DEST/shard$k/" 2>/dev/null
    fi
  done
  (( done_n == ${#PODS[@]} )) && { echo "all ${#PODS[@]} shards ended"; exit 0; }
  sleep "$POLL_S"
done
