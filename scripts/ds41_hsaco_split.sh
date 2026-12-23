#!/usr/bin/env bash
# Offline, compile-only (no GPU, no /dev/kfd): the 17 split DS41 objects on both toolchains = 34 objects.
#   usage: ds41_hsaco_split.sh OUT_DIR BUILD_TOOLS_DIR   (BUILD_TOOLS_DIR holds vj_isa_scan + vj_hsaco_gate)
set -euo pipefail
OUT=$1; BT=$2; HERE=$(cd "$(dirname "$0")" && pwd); K=$HERE/../ops/kernels
for TOOL in therock rocm641; do
  O=$OUT/$TOOL; mkdir -p "$O"; objs=()
  for r in 1 2 3 4 5 6; do for k in 3 6; do
    n=vj_router_r${r}k${k}
    "$HERE/ds41_hsaco_build.sh" $TOOL "$K/vj_router_sqrtsoftplus_topp.hip" "$O" $n -DVJ_ROUTER_ONLY_R=$r -DVJ_ROUTER_ONLY_K=$k &
    objs+=("$O/$n.hsaco")
  done; done
  for mt in 1 2 4 8; do
    n=vj_mla_olora_mt$mt
    "$HERE/ds41_hsaco_build.sh" $TOOL "$K/vj_mla_olora_sliding_delta.hip" "$O" $n -DVJ_MLA_PART=1 -DVJ_MLA_ONLY_MT=$mt &
    objs+=("$O/$n.hsaco")
  done
  "$HERE/ds41_hsaco_build.sh" $TOOL "$K/vj_mla_olora_sliding_delta.hip" "$O" vj_mla_kv_ring -DVJ_MLA_PART=2 &
  objs+=("$O/vj_mla_kv_ring.hsaco")
  wait
  python3 -I "$HERE/ds41_hsaco_audit.py" $TOOL "$BT" "${objs[@]}" | tee "$OUT/audit_$TOOL.txt"
done
