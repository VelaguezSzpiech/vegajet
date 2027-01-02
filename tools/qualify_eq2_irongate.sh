#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU only. Exercise the exact upstream-compiled gfx906 path; never disable a
# missing-instruction, bounds, value or resource check.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
build=${VJ_EQ2_BUILD:-"$root/build/hsaco-upstream-gfx906"}
cmake -S . -B "$build" -G Ninja -DVEGAJET_CPU_ONLY=ON -DVEGAJET_HSACO_ONLY=ON -DVEGAJET_GFX_ARCH=gfx906
cmake --build "$build" --target upstream_vj_moe_eq2
cache="$build/CMakeCache.txt"
tool() { sed -n "s|^$1:FILEPATH=||p" "$cache"; }
cc=$(tool VJ212_CLANG); bundler=$(tool VJ212_BUNDLER); od=$(tool VJ212_LLVM_OBJDUMP); ro=$(tool VJ212_LLVM_READOBJ)
python=${PYTHON:-python3}
for f in "$cc" "$bundler" "$od" "$ro"; do test -x "$f"; done
co="$build/hsaco/gfx906/vj_moe_eq2.hsaco"
"$python" tools/hsaco_audit.py --manifest ops/kernels/hsaco_gates.txt --arch gfx906 --objdump "$od" --readobj "$ro" "$co"
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/contract.bundle" "$tmp/contract.hsaco"; rmdir -- "$tmp"' EXIT
"$cc" -x hip --offload-arch=gfx906 --cuda-device-only -nogpulib -O3 \
    "--rocm-path=$root/third_party/hip_shim" -I"$root/third_party/hip_shim/include" -I"$root" \
    -o "$tmp/contract.bundle" tests/eq2_irongate_contract.hip
"$bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    "--input=$tmp/contract.bundle" "--output=$tmp/contract.hsaco" --unbundle
"$python" tests/test_eq2_irongate_contract.py "$tmp/contract.hsaco" --objdump "$od"
for shape in 1:512:160 4:512:160 8:512:192 4:1024:160; do
    IFS=: read -r m d f <<< "$shape"
    for k in down gu4 gu3; do
        "$python" tests/eq2_irongate_probe.py "$co" --objdump "$od" --kernel "$k" \
            --tokens "$m" --model-width "$d" --ff-width "$f"
    done
done
# Exercise two active experts, not only repeated hits on a single expert.
for k in down gu4 gu3; do
    "$python" tests/eq2_irongate_probe.py "$co" --objdump "$od" --kernel "$k" \
        --tokens 4 --routed-experts 2 --model-width 512 --ff-width 160
done
