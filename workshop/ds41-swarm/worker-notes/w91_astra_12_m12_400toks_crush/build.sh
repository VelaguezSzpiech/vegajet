#!/bin/bash
set -eu
export TMPDIR=$PWD ROCM_PATH=$HOME/therock-7.12
exec 9<../locks/compile_0.lock
flock 9
for k in "$@"; do
 flags=(-mllvm -disable-machine-licm)
 case $k in
 head) src=head_batch; obj=head_batch_m12; flags+=(-DVJ_VERIFY_M12);;
 seed) src=verify_compact; obj=$src; flags=();;
 gu) src=verify_gu_m12_compact; obj=verify_pmc_gu12; flags+=(-DVJ_VERIFY_PMC);;
 down) src=verify_down_v5; obj=verify_pmc_down12; flags+=(-DVJ_VERIFY_PMC -DVJ_VERIFY_M12);;
 esac
 out=hsaco/vj_ds41_$obj.hsaco
 nice -n 15 "$ROCM_PATH/bin/hipcc" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -Iwork "${flags[@]}" work/ops/kernels/vj_ds41_$src.hip -o "$k.bundle"
 "$ROCM_PATH/llvm/bin/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$k.bundle" --output="$out" --unbundle
 python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 "$out" || echo FAILED-$k
 done
