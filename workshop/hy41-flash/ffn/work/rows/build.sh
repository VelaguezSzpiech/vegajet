#!/bin/bash
# build.sh   k-row objects into /srv/dev-bulk/builds/hy41/ffn/rows/mod. Through ../../light.sh, from ffn/codepack.
set -e; O=${OUT:-/srv/dev-bulk/builds/hy41/ffn/rows}; R=/srv/dev/opt/therock-7.12; export TMPDIR=$O; mkdir -p $O/mod
for k in ${KS:-1 2 3 4}; do
$R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. -DVJ_HY_K=$k -x hip ops/kernels/vj_hy41_rows.hip -o $O/k$k.bundle
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/k$k.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/mod/rows_k$k.hsaco; rm $O/k$k.bundle
done
