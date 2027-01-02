#!/usr/bin/env bash
# Offline (CPU only) lowering audit.  Builds tools/plan_count.cpp against the repo's prebuilt libvegajet_core.a
# (read-only link) and, for the patched rows, against src_patched/vm_lower_ds41.cpp (staged copy; repo untouched).
# Never opens /dev/kfd, never calls gpuq.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=/srv/dev-bulk/vj-ds41-swarm/repo
FIX=${VJ_DS41_FIXTURE:-$MNT/e/models-test/deepseek-v4.1-flash-1214}   # safetensors headers + config.json (read-only)
mkdir -p "$HERE/build" "$HERE/results"
INC="-I$R/build-gpu/generated -I$R -I$R/include"
DEF="-DVEGAJET_BUILD_ROCM_PATH=\"/x\" -DVEGAJET_DEFAULT_HSACO_DIR=\"/nonexistent\" -DVEGAJET_VULKAN=0 -DVJ_OFFLOAD_PTX=\"/x\""
LIBS="$R/build-gpu/libvegajet_core.a -lgomp -lpthread -ldl $R/build-gpu/libvj_planner.a"
g++ -O1 -std=c++17 -fopenmp $DEF $INC "$HERE/tools/plan_count.cpp" -o "$HERE/build/plan_count" $LIBS
g++ -c -O2 -std=c++17 -fopenmp $DEF $INC "$HERE/src_patched/vm_lower_ds41.cpp" -o "$HERE/build/vm_lower_ds41_patched.o"
g++ -O1 -std=c++17 -fopenmp $DEF $INC "$HERE/tools/plan_count.cpp" "$HERE/build/vm_lower_ds41_patched.o" -o "$HERE/build/plan_count_patched" $LIBS
OUT="$HERE/results/plan_matrix.txt"; : > "$OUT"
run() { local bin=$1; shift; { echo "=== [$bin] $*"; env "$@" "$HERE/build/$bin" "$FIX" | grep -E "launches=|tag (k7_|hc_boundary|router)|k7attr|hc_boundary_fused:|q2_layers"; } >> "$OUT"; }
run plan_count          X=baseline_promoted_defaults
run plan_count          VEGAJET_DS41_MAX_EXPERTS=5
run plan_count          VEGAJET_DS41_MAX_EXPERTS=4
run plan_count          VJ_DS41_HYBRID_Q2_LAYERS=4-35
run plan_count          VJ_DS41_HYBRID_Q2_LAYERS=0-39
run plan_count          VJ_DS41_HYBRID_Q2_LAYERS=auto13
run plan_count          VJ_DS41_Q2_MOE_LAYERS=4-35
run plan_count          VJ_DS41_Q2_MOE_LAYERS=auto13 VEGAJET_DS41_MAX_EXPERTS=5
run plan_count_patched  VJ_DS41_HYBRID_Q2_LAYERS=4-35 VJ_DS41_HYBRID_Q2_A8=1
run plan_count_patched  VJ_DS41_HYBRID_Q2_LAYERS=auto13 VJ_DS41_HYBRID_Q2_A8=1 VEGAJET_DS41_MAX_EXPERTS=5
run plan_count_patched  VJ_DS41_HYBRID_Q2_LAYERS=auto13 VEGAJET_DS41_VERIFY=6 VJ_DS41_HYBRID_Q2_A8=1   # inert off raw M=1
echo "wrote $OUT"
