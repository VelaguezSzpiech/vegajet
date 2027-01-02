#!/bin/bash
# joinbuild.sh NAME "G_D ..." [-DFLAGS]   joined modules into split9/NAME (2218 = gate 22, up 18)
# skip-uniform-regions: without it the compiler puts a branch on a constant mask between gate/up and down, and hy41_barrier_check.py refuses that
set -eu; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9/$1; F=$2; shift 2; mkdir -p $O; T=${TC:-/srv/dev/opt/therock-7.12}; L=$T/llvm/bin; [ -d $L ] || L=$T/lib/llvm/bin; export TMPDIR=$O ROCM_PATH=$T VEGAJET_ROCM_PATH=$T
for f in $F; do n=vj_hy41_join_$f; g=${f%_*}; u=$g; [ $g = 2218 ] && g=22 && u=18
 $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -ffp-contract=off -std=c++17 -mllvm -structurizecfg-skip-uniform-regions -I. -DVJ_HY_GFMT=$g -DVJ_HY_UFMT=$u -DVJ_HY_FMT=${f#*_} -DVJ_HY_VGPR=${VGPR:-32} -DVJ_HY_NAME=$n "$@" -x hip ops/kernels/vj_hy41_join.hip -o $O/last.bundle
 $L/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/last.bundle --output=$O/$n.hsaco
 echo "$n $(stat -c %s $O/$n.hsaco) $(/opt/rocm-6.4.1/llvm/bin/llvm-readelf --notes $O/$n.hsaco | grep -E 'vgpr_count|sgpr_count|vgpr_spill|sgpr_spill|private_segment_fixed|group_segment_f' | tr -s ' ' | tr '\n' ' ')"; done
