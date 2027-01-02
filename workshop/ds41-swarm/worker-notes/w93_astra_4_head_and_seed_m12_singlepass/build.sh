#!/bin/bash
set -euo pipefail
export TMPDIR=$PWD/tmp ROCM_PATH=/srv/dev/opt/therock-7.12 HIP_PLATFORM=amd
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
repo=/srv/dev-bulk/vj-ds41-swarm/repo
if [[ $1 == head ]]; then
 src=vj_ds41_head_batch; name=${src}_m12; flag=-DVJ_VERIFY_M12; abi=vj_ds41_verify_m12.abi
else
 src=vj_ds41_verify_compact; name=$src; flag=; abi=$src.kernargs
fi
out=hsaco/$name.hsaco
flock -x /tmp/vj-compile-0.lock nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -Itmp/base -Itmp/base/ops/kernels -I$repo $flag ops/kernels/$src.hip -o tmp/$name.bundle
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$name.bundle --output=$out --unbundle
python3 $repo/tools/vj_strict_gate.py --max-vgpr 40 $out | tee $1.gate
python3 $repo/tools/vj_strict_gate.py --max-vgpr 40 --kernarg-map $repo/ops/kernels/$abi $out > $1.abi.log
/opt/rocm/llvm/bin/llvm-readelf -SW $out | grep ' .text '
/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx906 $out > $1.isa
