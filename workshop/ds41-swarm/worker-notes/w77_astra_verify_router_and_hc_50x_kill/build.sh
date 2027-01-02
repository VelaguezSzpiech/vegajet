#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp ROCM_PATH=/srv/dev/opt/therock-7.12 HIP_PLATFORM=amd
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
exec 9<../locks/compile_0.lock
flock 9
for n in "$@"; do
 src=$n; flags=()
 case $n in
 vj_ds41_verify_pmc_hc6) src=vj_ds41_verify_hc_collapse_v2; flags=(-DVJ_VERIFY_PMC -mllvm -disable-machine-licm);;
 vj_dspark_straight) flags=(-mllvm -disable-machine-licm);;
 esac
 nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I. -I../repo "${flags[@]}" -o tmp/$n.bundle ops/kernels/$src.hip
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$n.bundle --output=hsaco/$n.hsaco --unbundle
 size -A hsaco/$n.hsaco | grep text
 /opt/rocm/llvm/bin/llvm-readobj --notes hsaco/$n.hsaco |grep -E 'vgpr_count|\.name: .*vj_|group_segment_fixed_size|private_segment_fixed_size' | head -16
done
