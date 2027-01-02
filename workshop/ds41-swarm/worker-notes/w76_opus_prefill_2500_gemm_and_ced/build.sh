#!/bin/bash
# Offline build + strict gate of the W76 turbo code object (no device access).
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp
T=/srv/dev/opt/therock-7.12
R=$PWD/../repo
export PATH=$T/llvm/bin:/opt/rocm/llvm/bin:$PATH
n=vj_prefill_turbo
nice -n15 $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I$R/ops/kernels -I$R -mllvm -disable-machine-licm \
  -o tmp/$n.bundle ops/kernels/$n.hip
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$n.bundle --output=$n.hsaco --unbundle
llvm-objdump -d --mcpu=gfx906 $n.hsaco > $n.s
llvm-readelf -n $n.hsaco > $n.notes
size -A $n.hsaco | grep .text
python3 -I $R/tools/vj_strict_gate.py --max-vgpr 64 --skip-manifest --gate-bin-dir $R/build-gpu --src ops/kernels/$n.hip $n.hsaco | tee $n.gate
