#!/bin/bash
set -eu
export TMPDIR=$PWD HIP_PLATFORM=amd ROCM_PATH=/srv/dev/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
exec 9</tmp/vj-compile-0.lock
flock 9
for k in "$@"; do
 flags=(-DVJ_VERIFY_PMC -mllvm -disable-machine-licm)
 case $k in
 pmc_gu12) src=gu_m12_compact;;
 pmc_down12) src=down_v5; flags+=(-DVJ_VERIFY_M12);;
 macro_router) src=macro_router; flags=(-DVJ_MACRO_STANDALONE);;
 esac
 f=hsaco/vj_ds41_verify_$k
 nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I. "${flags[@]}" -o $k.bundle ops/kernels/vj_ds41_verify_$src.hip
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$k.bundle --output=$f.hsaco --unbundle
 python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 $f.hsaco
 llvm-objdump -d --mcpu=gfx906 $f.hsaco > $k.isa
 size -A $f.hsaco | grep .text
done
