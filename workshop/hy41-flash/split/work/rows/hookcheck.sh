#!/bin/bash
# hookcheck.sh   vj_hy41_gu_s64 (54483f00) and vj_hy41_down_x64 (45cb4d8f) built from the old and from the present source: the files must be equal
cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9/hook; mkdir -p $O/old/ops/kernels; export TMPDIR=$O T=/srv/dev/opt/therock-7.12; export ROCM_PATH=$T
git archive 54483f00 ops/kernels core | tar -x -C $O/old; git show 45cb4d8f:ops/kernels/vj_hy41_down_x64.hip > $O/old/ops/kernels/vj_hy41_down_x64.hip; git show 45cb4d8f:ops/kernels/vj_hy41_down_x64_abi.hpp > $O/old/ops/kernels/vj_hy41_down_x64_abi.hpp
C="$T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -ffp-contract=off -std=c++17 "
one() { n=$1; f=$2; shift 2; for s in old new; do d=.; [ $s = old ] && d=$O/old; (cd $d && $C -I. "$@" -DVJ_HY_NAME=$n -x hip ops/kernels/$f.hip -o $O/$s.bundle); done; cmp $O/old.bundle $O/new.bundle && echo "$n equal"; }
for f in $1; do one vj_hy41_gu_s64_$f vj_hy41_gu_s64 -DVJ_HY_GFMT=${f%_*} -DVJ_HY_UFMT=${f#*_} -DVJ_HY_VGPR=40; done
for f in $2; do one vj_hy41_down_x64_$f vj_hy41_down_x64 -DVJ_HY_FMT=$f -DVJ_HY_VGPR=32; done
