#!/bin/bash
# dsbuild.sh NAME FMTS -DFLAGS   vj_hy41_down_rows from w2 -> draft2/down/NAME
set -eu; cd /srv/dev-bulk/builds/hy41/draft2/w2; O=/srv/dev-bulk/builds/hy41/draft2/down/$1; F=$2; shift 2; mkdir -p $O; T=/opt/rocm-6.4.1; export TMPDIR=$O
for f in $F; do case $f in 23) q=iq4xs;; 21) q=iq3s;; 18) q=iq3xxs;; esac; n=vj_hy41_down_rows_$q
 ROCM_PATH=$T $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -ffp-contract=off -I. -DVJ_HY_FMT=$f -DVJ_HY_NAME=$n "$@" -x hip ops/kernels/vj_hy41_down_rows.hip -o $O/last.bundle
 $T/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/last.bundle --output=$O/down$f.hsaco; $T/llvm/bin/llvm-objdump -d $O/down$f.hsaco > $O/down$f.isa
 echo "$n $(stat -c %s $O/down$f.hsaco) $($T/llvm/bin/llvm-readelf --notes $O/down$f.hsaco | grep -E 'vgpr_count|sgpr_count|vgpr_spill|sgpr_spill|private_segment_fixed|group_segment_fixed' | tr -s ' ' | tr '\n' ' ')"; done
