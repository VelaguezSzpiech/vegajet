#!/bin/bash
# Waits until Neon answers again, then starts the four lanes, each capped at 6 GB without swap.
cd /srv/dev/projects/ds41-iq1m; end=$(( $(date +%s) + 6*3600 )); sleep ${1:-0}
until timeout 90 agy -p "Reply OK only." --model gemini-4-neon-high --no-server 2>&1 | tail -1 | grep -q '^OK'; do
  [ $(date +%s) -gt $end ] && { echo "Neon still without quota after 6 h, nothing started"; exit 1; }; sleep 600; done
echo "Neon answers at $(date +%H:%M), starting four lanes"
for l in flow attn experts astra; do systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 ./run-lane.sh $l agy & sleep 2; done; wait
