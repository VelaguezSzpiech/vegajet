#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
B=${B:-/srv/dev-bulk/builds/m5n/fast}
P=${P:-/srv/dev/projects/m5n-fast}
ROCM=${VEGAJET_ROCM_PATH:-/srv/dev/opt/therock-7.12}
mkdir -p "$HERE/tmp"

# Host-only compile (zero new HIP kernels). Reuses read-only flush_l2_co.hpp and m5n_heat.hpp.
export TMPDIR="$HERE/tmp"
bash "$B/verified-build" s4score-host \
  "$ROCM/lib/llvm/bin/clang++" -O2 -std=c++17 -Wall -Wextra -mfma -pthread \
  -D__HIP_PLATFORM_AMD__ \
  -I"$P" \
  -I"$B/path-b/score" \
  -I"$ROCM/include" \
  "$HERE/s4score_bench.cpp" \
  -L"$ROCM/lib" -lamdhip64 -Wl,-rpath,"$ROCM/lib" \
  -o "$HERE/s4score_bench"

echo "Built $HERE/s4score_bench"
