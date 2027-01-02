#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
R=$VEGAJET_ROCM_PATH
if [[ $1 = check ]]; then
  o=$PWD/$2
  (nice -n19 sh ../../fused/work/check.sh "$PWD/../src" "$o" && echo 0 > "$o.rc" || echo 1 > "$o.rc") > "$o.log" 2>&1 </dev/null &
  echo $!
else
  k=vj_q4_$1
  nice -n19 $R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I${D:-../src} -I../src -x hip ${D:-../src/ops/kernels/q4}/$k.hip -o $k.hsaco
  $R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$k.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$k.co
  nice -n19 python3 ../src/tools/vj_strict_gate.py $k.co > $k.gate || grep -A3 FAIL $k.gate
fi
