#!/usr/bin/env bash
set -euo pipefail
cd /srv/dev/projects/ds41-iq1m/flow/work
for f in 0 1 0 1; do
  echo "=== CSA_M1=$f m=1 cv=512 np=8 ==="
  VJ_FLOW_CHAIN_TIMING=1 VJ_FLOW_CSA_M1=$f VJ_FLOW_CHAIN_M=1 VJ_FLOW_CHAIN_CV=512 VJ_FLOW_CHAIN_NP=8 ./iq_flow_m6_probe_cur --tp3 mod_csam1 --chain
done
for f in 0 1; do
  echo "=== CSA_M1=$f m=1 cv=0 np=1 ==="
  VJ_FLOW_CHAIN_TIMING=1 VJ_FLOW_CSA_M1=$f VJ_FLOW_CHAIN_M=1 VJ_FLOW_CHAIN_CV=0 VJ_FLOW_CHAIN_NP=1 ./iq_flow_m6_probe_cur --tp3 mod_csam1 --chain
done
echo "=== CSA_M1=1 m=6 cv=0 np=1 ==="
VJ_FLOW_CHAIN_TIMING=1 VJ_FLOW_CSA_M1=1 VJ_FLOW_CHAIN_M=6 VJ_FLOW_CHAIN_CV=0 VJ_FLOW_CHAIN_NP=1 ./iq_flow_m6_probe_cur --tp3 mod_csam1 --chain
