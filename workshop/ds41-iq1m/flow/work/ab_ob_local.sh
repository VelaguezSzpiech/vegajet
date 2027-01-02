#!/usr/bin/env bash
set -euo pipefail
MOD=/srv/dev/projects/ds41-iq1m/main/work/step/g1/mod
PROBE=/srv/dev/projects/ds41-iq1m/flow/work/iq_flow_m6_probe_cur

for M in 6 4 3 2 1; do
  echo "=== ABBA m=$M: OB_LOCAL_PUSH=0 (A1) ==="
  VJ_FLOW_CHAIN_M=$M VJ_FLOW_CHAIN_CV=0 VJ_FLOW_CHAIN_NP=1 VJ_FLOW_CHAIN_HASH=1 VJ_FLOW_OB_LOCAL_PUSH=0 "$PROBE" --tp3 "$MOD" --chain
  echo "=== ABBA m=$M: OB_LOCAL_PUSH=1 (B1) ==="
  VJ_FLOW_CHAIN_M=$M VJ_FLOW_CHAIN_CV=0 VJ_FLOW_CHAIN_NP=1 VJ_FLOW_CHAIN_HASH=1 VJ_FLOW_OB_LOCAL_PUSH=1 "$PROBE" --tp3 "$MOD" --chain
done
echo "=== m=6 cv=512 np=8 OB_LOCAL_PUSH=0 vs 1 ==="
VJ_FLOW_CHAIN_M=6 VJ_FLOW_CHAIN_CV=512 VJ_FLOW_CHAIN_NP=8 VJ_FLOW_CHAIN_HASH=1 VJ_FLOW_OB_LOCAL_PUSH=0 "$PROBE" --tp3 "$MOD" --chain
VJ_FLOW_CHAIN_M=6 VJ_FLOW_CHAIN_CV=512 VJ_FLOW_CHAIN_NP=8 VJ_FLOW_CHAIN_HASH=1 VJ_FLOW_OB_LOCAL_PUSH=1 "$PROBE" --tp3 "$MOD" --chain
