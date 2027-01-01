#!/usr/bin/env bash
set -u
cd /srv/dev/projects/ds41-iq1m/flow/work
for f in 0 536870912 67108864 603979776; do
  echo "=== EXCH_FLAGS=$f ==="
  VJ_FLOW_EXCH_FLAGS=$f VJ_FLOW_Y_PUSH=1 ./iq_flow_m6_probe --tp3 joined_flowm6_v7 --chain
done
echo "=== EXCH_FLAGS=0 repeat ==="
VJ_FLOW_EXCH_FLAGS=0 VJ_FLOW_Y_PUSH=1 ./iq_flow_m6_probe --tp3 joined_flowm6_v7 --chain
