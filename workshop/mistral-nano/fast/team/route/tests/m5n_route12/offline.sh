#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run from the staging root only. No driver, simulator, repo, or gate-tree writes.
set -euo pipefail
ulimit -c 0
export VJ_ALLOW_GPU=0 TMPDIR="$PWD/tmp" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P=${P:-/srv/dev/projects/m5n-fast}
B=${B:-/srv/dev-bulk/builds/m5n/fast}
export VJ_THEROCK=${VJ_THEROCK:-/srv/dev/opt/therock-7.12}
T=tests/m5n_route12
K=ops/kernels/m5n/vj_m5n_route.hip
mkdir -p tmp local-gate
python3 -B "$T/check_routes.py" "$B/../release/work/ten100.xSt4H2" | tee routes.log
clang++ -O2 -std=c++20 -fno-strict-aliasing -I. -I"$P/tests/m5n_fast_emu" -I"$P" "$T/cpu.cpp" -o cpu
./cpu "$B/low/captured.bin" real12.bin | tee cpu.log
# The shared gate's compiled-in table predates this symbol. Use its scanner,
# then also build the real manifest gate with only the staged table change.
python3 -B - "$P" <<'PY'
import sys
from pathlib import Path
s=(Path(sys.argv[1])/'CMakeLists.txt').read_text()
a=s.index('set(VJ_GATE_MANIFEST ')
b=s.index('\n',s.index('file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/generated/hsaco_gates.inc"',a))
Path('tmp/table.cmake').write_text('cmake_minimum_required(VERSION 3.22)\n'+s[a:b]+'\n')
PY
cmake -P tmp/table.cmake
c++ -O2 -std=c++17 -Igenerated -I"$P" -I"$P/include" "$P/tools/hsaco_gate_main.cpp" "$P/core/hsaco_gate.cpp" "$P/core/grid_planner.cpp" -pthread -o local-gate/vj_hsaco_gate
cp "$B/gates/bin/vj_isa_scan" local-gate/
flags=(-DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -DM5N_GROUP=4 -DM5N_DIRECT_ONLY)
bash "$B/compile-co" "$PWD/fused" "$K" "${flags[@]}" -DM5N_DIRECT_GROUPED12=1 -DM5N_ROUTE_WAVES=12
bash "$B/compile-co" "$PWD/old4" "$K" "${flags[@]}" -DM5N_DIRECT_GROUPED=1 -DM5N_ROUTE_WAVES=4
"$VJ_THEROCK/lib/llvm/bin/llvm-objdump" -d --mcpu=gfx906 fused.co > fused.isa
# Confirm both stock code objects and the old four-row candidate stay byte-identical.
for mode in old4 stock4 stock8; do
    opts=(-DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30)
    if [[ $mode == old4 ]]; then
        opts+=(-DM5N_GROUP=4 -DM5N_DIRECT_ONLY -DM5N_DIRECT_GROUPED=1 -DM5N_ROUTE_WAVES=4)
    else
        opts+=(-DM5N_GROUP="${mode#stock}")
    fi
    bash "$B/compile-co" "$PWD/tmp/$mode.before" "$P/$K" "${opts[@]}"
    bash "$B/compile-co" "$PWD/tmp/$mode.after" "$K" "${opts[@]}"
    cmp "tmp/$mode.before.co" "tmp/$mode.after.co"
    echo "PASS unchanged $mode code object"
done
strict=(python3 -B "$P/tools/vj_strict_gate.py" --max-vgpr 48 --src "$K" --kernarg-map tools/m5n/compact_abi.txt)
"${strict[@]}" --gate-bin-dir "$B/gates/bin" --skip-manifest fused.co old4.co | tee strict.log
"${strict[@]}" --gate-bin-dir local-gate fused.co old4.co | tee manifest.log
hip=("$VJ_THEROCK/bin/hipcc" --offload-arch=gfx906 -fuse-cuid=none -O3 -std=c++17 -I. "$T/probe.hip")
"${hip[@]}" -o route-probe
"${hip[@]}" -DROUTE_COLD_BENCH -o route-cold
sh -n tools/m5n/build_engine.sh
"$VJ_THEROCK/lib/llvm/bin/clang++" -mssse3 -std=c++20 -O2 -DM5N_LONG_SWARM -DM5N_PACKED \
    -DM5N_TEN -DM5N_WIDE30 -DM5N_RADIX -DM5N_LOAD_SSE2 -DM5N_FAST_ARENA -DM5N_WAVE_SPLIT \
    -DM5N_FUSED_ROWS -DM5N_STACKED_SELECT -DM5N_PACKED_SCORE -DM5N_SCORE_COARSE=2 \
    -DM5N_SCORE_FINE=1 -DM5N_FULL_CHUNK -DM5N_ROUTE12 -I. -I"$P" -I"$P/ops/kernels/m5n" \
    -I"$VJ_THEROCK/include" tools/m5n/vj_m5n_engine.cpp "$P/core/gguf_reader.cpp" \
    -L"$VJ_THEROCK/lib" -lcrypto -lhsa-runtime64 -pthread -Wl,-rpath,"$VJ_THEROCK/lib" -o engine-host
printf 'Built only: engine-host, route-probe and route-cold (not executed)\n'
