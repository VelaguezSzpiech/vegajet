#!/bin/bash
# down_build.sh   k-row expert down kernels. Through ../../light.sh, from ffn/codepack.
set -e; O=/srv/dev-bulk/builds/hy41/ffn/rows; R=/srv/dev/opt/therock-7.12; export TMPDIR=$O; mkdir -p ${OUT:-$O/down} $O/bundle
for f in ${FMTS:-23:iq4xs 21:iq3s 18:iq3xxs}; do n=vj_hy41_down_rows_${f#*:}
$R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. ${DEF:-} -DVJ_HY_FMT=${f%:*} -DVJ_HY_NAME=$n -x hip ops/kernels/vj_hy41_down_rows.hip -o $O/bundle/$n.bundle
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/bundle/$n.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=${OUT:-$O/down}/$n.hsaco
done
