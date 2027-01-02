#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Internal phase. Called in a fresh scratch tree under heavy.sh, never on a pack.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PATH="$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH"
for tree in stock src; do
    mkdir "$tree-build"
    t=$PWD/$tree b=$PWD/$tree-build
    hipcc --genco --offload-arch=gfx906 -O3 -std=c++17 -ffp-contract=off -fuse-cuid=none -I"$t" -o "$b/index.bundle" "$t/ops/kernels/vj_hy41_stripe_index.hip"
    clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$b/index.bundle" --output="$b/vj_hy41_stripe_index.hsaco" --unbundle
    cmake -S "$t" -B "$b" -DVEGAJET_CPU_ONLY=ON
    (cd "$t"; g++ -std=c++20 -O1 -I. -Iinclude -I"$b/generated" -I/usr/include/libdrm tests/test_hy41_module_gate.cpp core/{hsaco_gate,hsaco_bundle,grid_planner}.cpp -o "$b/module_gate")
done
python3 -B "$here/addon.py"
hipcc --genco --offload-arch=gfx906 -O3 -std=c++17 -ffp-contract=off -fuse-cuid=none -I"$PWD/src" -o addon.bundle addon.hip
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=addon.bundle --output=vj_hy41_d02.hsaco --unbundle
clang++ -std=c++20 -O2 -Isrc -Isrc/include -I/usr/include/libdrm "$here/shapes.cpp" -o shapes
