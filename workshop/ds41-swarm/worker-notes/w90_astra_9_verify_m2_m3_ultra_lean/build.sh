#!/bin/bash
set -eu
export TMPDIR=$PWD HIP_PLATFORM=amd PYTHONDONTWRITEBYTECODE=1
export ROCM_PATH=/srv/dev/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$PATH
cd src
build() {
 local name=../hsaco/vj_ds41_verify_$1.hsaco file=ops/kernels/vj_ds41_verify_$2.hip
 shift 2
 flock /tmp/vj-compile-0.lock nice -n 15 hipcc --genco --offload-arch=gfx906 -std=c++20 -O3 -I. "$file" "$@" -o ../gpu.bundle
 /opt/rocm/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=../gpu.bundle --output="$name" --unbundle
 python3 ../../repo/tools/vj_strict_gate.py --max-vgpr 40 "$name"
 /opt/rocm/llvm/bin/llvm-readelf -SW "$name" | grep ' .text '
}
for m in 2 3; do
 build dense_v5_m$m dense_v5_m$m -mllvm -disable-machine-licm
 build pmc_gu$m gu_compact -DVJ_VERIFY_MAXM=$m -DVJ_VERIFY_PMC -mllvm -disable-machine-licm
 build pmc_down$m down_v5 -DVJ_VERIFY_MAXM=$m -DVJ_VERIFY_PMC -mllvm -disable-machine-licm
done
build ultra_chain flat_chain -DVJ_VERIFY_ULTRA -mllvm -disable-machine-licm
build ultra_wob_ar ultra_wob_ar
