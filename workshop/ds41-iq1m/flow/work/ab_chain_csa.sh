#!/usr/bin/env bash
set -u
cd /srv/dev/projects/ds41-iq1m/flow/work
echo "=== CSA_T3=0 (generic) ==="
VJ_FLOW_CSA_T3=0 ./iq_flow_m6_probe --tp3 joined_flowm6_v8 --chain
echo "=== CSA_T3=1 (t3) ==="
VJ_FLOW_CSA_T3=1 ./iq_flow_m6_probe --tp3 joined_flowm6_v8 --chain
