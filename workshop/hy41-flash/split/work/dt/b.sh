#!/bin/bash
# b.sh NAME -DFLAGS   -> split9/dt/NAME.hsaco
set -eu; cd /srv/dev-bulk/builds/hy41/split9/wk; O=/srv/dev-bulk/builds/hy41/split9/dt; n=$1; shift; T=/opt/rocm-6.4.1; export TMPDIR=$O ROCM_PATH=$T
timeout 100 $T/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -mllvm -structurizecfg-skip-uniform-regions -I. -DVJ_HY_FMT=${F:-23} -DVJ_HY_NAME=vj_hy41_down_rt_${F:-23} "$@" -x hip ops/kernels/vj_hy41_down_rt.hip -o $O/last.bundle
$T/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/last.bundle --output=$O/$n.hsaco; $T/llvm/bin/llvm-objdump -d $O/$n.hsaco > $O/$n.isa
echo "$n $(stat -c %s $O/$n.hsaco) $($T/llvm/bin/llvm-readelf --notes $O/$n.hsaco | grep -E 'vgpr_count|sgpr_count|vgpr_spill|sgpr_spill|private_segment_fixed|group_segment_fixed' | tr -s ' ' | tr '\n' ' ')"
