#!/usr/bin/env bash
set -euo pipefail
MOD=/srv/dev/projects/ds41-iq1m/main/work/step/g1/mod
PROBE=/srv/dev/projects/ds41-iq1m/flow/work/iq_flow_m6_probe_cur

for M in 1 6; do
  echo "=== CHAIN ABBA m=$M cv=512 np=8: SHARED_OVERLAP=0 (A1) ==="
  VJ_FLOW_CHAIN_M=$M VJ_FLOW_CHAIN_CV=512 VJ_FLOW_CHAIN_NP=8 VJ_FLOW_CHAIN_HASH=1 VJ_FLOW_SHARED_OVERLAP=0 "$PROBE" --tp3 "$MOD" --chain
  echo "=== CHAIN ABBA m=$M cv=512 np=8: SHARED_OVERLAP=1 (B1) ==="
  VJ_FLOW_CHAIN_M=$M VJ_FLOW_CHAIN_CV=512 VJ_FLOW_CHAIN_NP=8 VJ_FLOW_CHAIN_HASH=1 VJ_FLOW_SHARED_OVERLAP=1 "$PROBE" --tp3 "$MOD" --chain
done
echo "=== CHAIN ABBA m=1 cv=0 np=1: SHARED_OVERLAP=0 vs 1 ==="
VJ_FLOW_CHAIN_M=1 VJ_FLOW_CHAIN_CV=0 VJ_FLOW_CHAIN_NP=1 VJ_FLOW_CHAIN_HASH=1 VJ_FLOW_SHARED_OVERLAP=0 "$PROBE" --tp3 "$MOD" --chain
VJ_FLOW_CHAIN_M=1 VJ_FLOW_CHAIN_CV=0 VJ_FLOW_CHAIN_NP=1 VJ_FLOW_CHAIN_HASH=1 VJ_FLOW_SHARED_OVERLAP=1 "$PROBE" --tp3 "$MOD" --chain
