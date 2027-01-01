#!/usr/bin/env bash
set -u
cd /srv/dev/projects/ds41-iq1m/flow/work
echo "=== Y_PUSH=0 (GTT fallback) ==="
VJ_FLOW_Y_PUSH=0 ./iq_flow_m6_probe --tp3 joined_flowm6_v7 --chain
echo "=== Y_PUSH=1 run a ==="
VJ_FLOW_Y_PUSH=1 ./iq_flow_m6_probe --tp3 joined_flowm6_v7 --chain
echo "=== Y_PUSH=1 run b ==="
VJ_FLOW_Y_PUSH=1 ./iq_flow_m6_probe --tp3 joined_flowm6_v7 --chain
