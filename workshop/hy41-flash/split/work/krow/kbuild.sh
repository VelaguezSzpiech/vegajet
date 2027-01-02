#!/bin/bash
# kbuild.sh NAME...   modules of ops/kernels/NAME.hip into split9/krow/mod (flags of the one-row kernels: tools/hy41_ffn_build.sh)
O=/srv/dev-bulk/builds/hy41/split9/krow; cd /srv/dev-bulk/builds/hy41/split9/wk; export TMPDIR=$O ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
for n in "$@"; do F=; case $n in vj_hy41_rkt|vj_hy41_rmi) F="-mllvm -structurizecfg-skip-uniform-regions";; esac
  hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off $F -x hip ops/kernels/$n.hip -o $O/last.bundle || exit 1
  clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/last.bundle --output=$O/mod/$n.hsaco
  llvm-readelf --notes $O/mod/$n.hsaco | grep -E '\.name: +vj|vgpr_count|gpr_spill|sgpr_count|group_segment_fixed|private_segment_fixed' | tr -s ' ' | paste -sd' ' | sed 's/ \.group_seg/\n.group_seg/g'
done
