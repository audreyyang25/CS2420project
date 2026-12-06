#!/usr/bin/env bash
# From the Mac: the smoke check on a shard's first REAL records (pod 0 ran without the smoke on 2026-12-06).
#   SSH_KEY=... bash fulltest_check_shard.sh <host> <port> [shard]
# Prints the shard's log tail, records per condition, conditions with no record yet, selector records
# with no selector_ms, and any [skip] other than run.py's legitimate "no annotated evidence" one.
set -euo pipefail
HOST=${1:?host} PORT=${2:?port} SHARD=${3:-0}
ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p "$PORT" -i "${SSH_KEY:-$HOME/.ssh/id_rsa}" "root@$HOST" \
  bash -s -- "$SHARD" <<'POD'
set -uo pipefail
R=/workspace/results/fulltest/shard$1
echo "== log tail"; tail -n 8 "$R/logs/runpod_fulldev.log"
cd /root/CS2420project && source /root/venv/bin/activate
R="$R" python - <<'PY'
import collections, glob, json, os, re
from kvroute.config import load_config
R = os.environ["R"]
for cfg in ("labels_fulltest_convfinqa", "labels_fulltest_convqa"):
    seen, nosel, convs = collections.Counter(), collections.Counter(), set()
    for p in glob.glob(f"{R}/recompute/{cfg}.src*.jsonl"):
        if "dryrun" in p:
            continue
        for line in open(p, encoding="utf-8"):
            o = json.loads(line)
            if "_meta" in o:
                continue
            seen[o["condition"]] += 1; convs.add(o["conv_id"])
            if o["condition"].startswith("recompute_") and o["condition"] != "recompute_evidence":
                if (o.get("features") or {}).get("selector_ms") is None:
                    nosel[o["condition"]] += 1
    want = load_config(cfg)["conditions"]
    print(f"== {cfg}: {len(convs)} conversations, records per condition {dict(sorted(seen.items()))}")
    if seen:
        print("   missing:", [c for c in want if not seen.get(c)], "| no selector_ms:", dict(nosel))
legit = re.compile(r"no annotated evidence, so no '")
for name in ("convfinqa", "convqa"):
    p = f"{R}/logs/fd_{name}.log"
    if os.path.exists(p):
        bad = [l.rstrip() for l in open(p, errors="replace") if "[skip]" in l and not legit.search(l)]
        print(f"== fd_{name}.log: {len(bad)} unexpected [skip]", *bad[:5], sep="\n   ")
PY
POD
