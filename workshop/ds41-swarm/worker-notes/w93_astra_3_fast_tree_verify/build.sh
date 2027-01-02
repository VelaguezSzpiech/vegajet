#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp ROCM_PATH=/srv/dev/opt/therock-7.12 PYTHONDONTWRITEBYTECODE=1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
for k in tree tree_idx compact moe_prep_fused moe_prep_pre6; do
 n=vj_ds41_verify_$k; flags=()
 case $k in tree*) n=${n}_m;; moe_prep_pre6) k=flat_hc; flags=(-mllvm -disable-machine-licm -DVJ_MOE_PREP_PRE_ONLY);; moe*) flags=(-mllvm -disable-machine-licm);; esac
 flock /tmp/vj-compile-0.lock nice -n15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I. "${flags[@]}" -o tmp/$n.bundle ops/kernels/vj_ds41_verify_$k.hip
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$n.bundle --output=hsaco/$n.hsaco --unbundle
 python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 hsaco/$n.hsaco
done
