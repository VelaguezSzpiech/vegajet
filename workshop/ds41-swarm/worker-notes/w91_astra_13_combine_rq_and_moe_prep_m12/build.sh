#!/bin/bash
set -eu
export TMPDIR=$PWD ROCM_PATH=/srv/dev/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
cd src
for name in "$@"; do
 src=$name; opts=(-mllvm -disable-machine-licm)
 case $name in
 moe_prep_fused12) src=moe_prep_fused; opts+=(-DVJ_MOE_PREP_WIDE);;
 moe_prep_pre12) src=flat_hc; opts+=(-DVJ_MOE_PREP_WIDE);;
 moe_prep_pre6) src=flat_hc; opts+=(-DVJ_MOE_PREP_PRE_ONLY);;
 woa_quant) opts=();;
 esac
 out=../hsaco/vj_ds41_verify_$name.hsaco
 flock /tmp/vj-compile-0.lock nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I. "${opts[@]}" ops/kernels/vj_ds41_verify_$src.hip -o ../$name.bundle
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=../$name.bundle --output=$out --unbundle
 python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 $out
 readelf -SW $out | grep ' .text '
done
