#!/bin/bash
set -eu
export ROCM_PATH=$HOME/therock-7.12 HIP_PLATFORM=amd TMPDIR=$PWD/tmp
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
mkdir -p tmp
exec 9</tmp/vj-compile-0.lock
flock 9
build() {
 local name=vj_ds41_verify_$1 file=src/ops/kernels/vj_ds41_verify_$2.hip
 shift 2
 nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -Isrc "$@" -o tmp/$name.bundle "$file"
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$name.bundle --output=hsaco/$name.hsaco --unbundle
 python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 hsaco/$name.hsaco
}
build short short
if [[ ${STANDALONE:-0} == 1 ]]; then build short_ar ultra_wob_ar -DVJ_VERIFY_SHORT_M1; fi
build short_rq combine_rq -DVJ_VERIFY_SHORT_RQ -mllvm -disable-machine-licm
