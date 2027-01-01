#!/bin/bash
set -eu
export TMPDIR="$PWD/build" HIP_PLATFORM=amd HOME="$PWD/build" XDG_CACHE_HOME="$PWD/build"
llvm=/opt/rocm/llvm/bin
for k in "$@"; do
 n=vj_hy41_${k}_m12
 b=build/$n
 nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++20 -Isource source/ops/kernels/$n.hip -o $b.bundle
 $llvm/clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$b.bundle --output=$b.hsaco
 $llvm/llvm-readelf -n $b.hsaco > $b.notes
 $llvm/llvm-objdump -h -d $b.hsaco > $b.isa
 grep -E 'vgpr|sgpr|segment_fixed_size|\.name: +vj_' $b.notes
 grep -m1 ' \.text ' $b.isa
 done
