#!/usr/bin/env bash
set -euo pipefail
cd /srv/dev/projects/ds41-iq1m/flow/work
for f in 0 1 0 1; do
  echo "=== POST_Y_SPLIT=$f m=1 cv=512 np=8 ==="
  VJ_FLOW_CHAIN_TIMING=1 VJ_FLOW_POST_Y_SPLIT=$f VJ_FLOW_CHAIN_M=1 VJ_FLOW_CHAIN_CV=512 VJ_FLOW_CHAIN_NP=8 ./iq_flow_m6_probe_cur --tp3 mod_posty --chain
done
for f in 0 1 0 1; do
  echo "=== POST_Y_SPLIT=$f m=1 cv=0 np=1 ==="
  VJ_FLOW_CHAIN_TIMING=1 VJ_FLOW_POST_Y_SPLIT=$f VJ_FLOW_CHAIN_M=1 VJ_FLOW_CHAIN_CV=0 VJ_FLOW_CHAIN_NP=1 ./iq_flow_m6_probe_cur --tp3 mod_posty --chain
done
for f in 0 1; do
  echo "=== POST_Y_SPLIT=$f m=6 cv=0 np=1 ==="
  VJ_FLOW_CHAIN_TIMING=1 VJ_FLOW_POST_Y_SPLIT=$f VJ_FLOW_CHAIN_M=6 VJ_FLOW_CHAIN_CV=0 VJ_FLOW_CHAIN_NP=1 ./iq_flow_m6_probe_cur --tp3 mod_posty --chain
done
echo "=== POST_Y_SPLIT=1 STAMP m=1 cv=512 np=8 ==="
VJ_FLOW_CHAIN_STAMP=1 VJ_FLOW_POST_Y_SPLIT=1 VJ_FLOW_CHAIN_M=1 VJ_FLOW_CHAIN_CV=512 VJ_FLOW_CHAIN_NP=8 ./iq_flow_m6_probe_cur --tp3 mod_posty --chain
