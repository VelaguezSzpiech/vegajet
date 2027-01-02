#!/usr/bin/env bash
set -u
cd /srv/dev/projects/ds41-iq1m/flow/work
echo "=== PREP_PUSH=0 (GTT) ==="
VJ_FLOW_PREP_PUSH=0 ./iq_flow_m6_probe --tp3 joined_flowm6_v7 --chain
echo "=== PREP_PUSH=1 (peer push) ==="
VJ_FLOW_PREP_PUSH=1 ./iq_flow_m6_probe --tp3 joined_flowm6_v7 --chain
