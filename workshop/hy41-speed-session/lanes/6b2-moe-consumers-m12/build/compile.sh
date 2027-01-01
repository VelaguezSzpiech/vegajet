#!/bin/bash
set -eu
cd "$(dirname "$0")/../source"
export TMPDIR=$(realpath ../build)
R=${ROCM_PATH:-/opt/rocm}
f=$2; name=vj_hy41_${1}_m12_${f}
"$R/llvm/bin/clang++" --rocm-path="$R" -x hip --offload-arch=gfx906 --cuda-device-only -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -mllvm -structurizecfg-skip-uniform-regions -I. -DVJ_HY_FMT=${f%_*} -DVJ_HY_UFMT=${f#*_} -DVJ_HY_NAME=$name ops/kernels/vj_hy41_${1}_m12.hip -o ../build/$name.bundle
"$R/llvm/bin/clang-offload-bundler" --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=../build/$name.bundle --output=../build/$name.hsaco
"$R/llvm/bin/llvm-readelf" -nSW ../build/$name.hsaco > ../build/$name.elf
"$R/llvm/bin/llvm-objdump" -d --mcpu=gfx906 ../build/$name.hsaco > ../build/$name.isa
rg 'vgpr_count|sgpr_count|spill|segment_fixed_size|\.text ' ../build/$name.elf
