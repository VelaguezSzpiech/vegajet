#!/bin/bash
# gu_build.sh   k-row expert gate/up kernels, five formats. Through ../../light.sh, from ffn/codepack. OUT folder, DEF extra defines, FMTS.
set -e; O=/srv/dev-bulk/builds/hy41/ffn/rows; R=/srv/dev/opt/therock-7.12; export TMPDIR=$O; mkdir -p ${OUT:-$O/gu} $O/bundle
for f in ${FMTS:-23:iq4xs 21:iq3s 22:iq2s 18:iq3xxs 16:iq2xxs}; do n=vj_hy41_gu_rows_${f#*:}; d=; [ ${f%:*} = 22 ] && d=-DVJ_HY_IQ2_DICT
$R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. ${DEF:-} $d -DVJ_HY_AHEAD=${AHEAD:-1} -DVJ_HY_FMT=${f%:*} -DVJ_HY_NAME=$n -x hip ops/kernels/vj_hy41_gu_rows.hip -o $O/bundle/$n.bundle
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/bundle/$n.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=${OUT:-$O/gu}/$n.hsaco
done
