#!/bin/bash
set -euo pipefail
source env.sh
mkdir -p tmp obj
src=ops/kernels/m5n/vj_m5n_once_strip.hip
mkdir -p obj/gate
{ echo 'cmake_minimum_required(VERSION 3.20)'; awk '/^set\(VJ_GATE_MANIFEST/{on=1} on{print} /^file\(CONFIGURE OUTPUT .*hsaco_gates.inc/{exit}' "$P/CMakeLists.txt"; } > tmp/gates.cmake
cmake -P tmp/gates.cmake
g++ -std=c++20 -O2 -I"$P" -I"$P/include" -Igenerated "$P/tools/hsaco_gate_main.cpp" "$P/core/hsaco_gate.cpp" "$P/core/grid_planner.cpp" -o obj/gate/vj_hsaco_gate
cp "$B/gates/bin/vj_isa_scan" obj/gate/
for m in "${@}"; do
    o=obj/long20_once$m
    hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 "${flags[@]}" -DONCE_M=$m -x hip "$src" -o "$o.hsaco"
    clang-offload-bundler --type=o --unbundle --input="$o.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$o.co"
    llvm-objdump -d --mcpu=gfx906 "$o.co" > "$o.isa"
    strict=(python3 -B "$P/tools/vj_strict_gate.py" --max-vgpr 40 --no-atomics --src "$src" --kernarg-map tools/m5n/compact_abi.txt)
    "${strict[@]}" --gate-bin-dir "$B/gates/bin" --skip-manifest "$o.co"
    obj/gate/vj_hsaco_gate "$o.co"
    "${strict[@]}" --gate-bin-dir obj/gate "$o.co"
done
