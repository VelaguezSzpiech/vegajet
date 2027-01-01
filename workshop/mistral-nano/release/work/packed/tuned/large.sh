#!/bin/bash
set -eu
cd "$(dirname "$0")"
src=$(realpath ../../../src)
rocm=/srv/dev/opt/therock-7.12
export TMPDIR="$PWD" OMP_NUM_THREADS=1
for mode in ${MODES:-20}; do
    flags=-DM5N_TEN
    if [ "$mode" = 20 ]; then flags="$flags -DM5N_WIDE20"; fi
    for part in ${PARTS:-1 2 3 4 5}; do
        out=long20_vj_m5n_r${mode}_${part}
        "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" -DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TILE $flags -DM5N_WIDE_PART=$part -I"$src/ops/kernels/m5n" -x hip "$src/ops/kernels/m5n/vj_m5n_lanes_large.hip" -o "$out.hsaco"
        "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out.co"
        echo "$out"; size -A "$out.co" | grep .text
        MIN=0 python3 -B ../../vgpr.py llvm-readelf-18 "$out.co"
    done
done
