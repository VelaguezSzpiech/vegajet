#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../source"
export TMPDIR=$(realpath ../build)
R=${ROCM_PATH:-/opt/rocm}
mkdir -p ../build/reference
for spec in gu_s64:16 gu_s64:18 gu_s64:21 gu_s64:22 gu_s64:22_18 gu_s64:23 down_rt:18 down_rt:21 down_rt:23; do
  base=${spec%:*}; f=${spec#*:}; old=$base
  if [[ $old == gu_s64 ]]; then old=gu_s64_rows; fi
  name=vj_hy41_${base}_m12_${f}; ref=vj_hy41_${old}_${f}; out=../build/reference/$ref
  "$R/llvm/bin/clang++" --rocm-path="$R" -x hip --offload-arch=gfx906 --cuda-device-only -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -mllvm -structurizecfg-skip-uniform-regions -I. -DVJ_HY_FMT=${f%_*} -DVJ_HY_UFMT=${f#*_} -DVJ_HY_NAME=$ref ops/kernels/vj_hy41_${old}.hip -o "$out.bundle"
  "$R/llvm/bin/clang-offload-bundler" --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$out.bundle" --output="$out.o"
  python3 -B tools/hy41_fp_check.py ../build/$name.hsaco:$name "$out.o:$ref"
done
