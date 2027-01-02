#!/bin/bash
set -e
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
r=$VEGAJET_ROCM_PATH; k=probe
nice -n 19 "$r/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$PWD/../src" -x hip "$PWD/../src/ops/kernels/q4/vj_q4_tp3_fused.hip" -o $k.hsaco
$r/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$k.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$k.co
python3 ../src/tools/vj_strict_gate.py $k.co
