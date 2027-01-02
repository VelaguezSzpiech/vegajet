#!/bin/bash
# parts-build.sh   vj_hy41_out_parts and its probe. Through ../../light.sh, from ffn/codepack.
set -e; O=/srv/dev-bulk/builds/hy41/ffn/s3; R=/srv/dev/opt/therock-7.12; export TMPDIR=$O; mkdir -p $O/parts
$R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. -x hip ops/kernels/vj_hy41_out_parts.hip -o $O/p.bundle
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/p.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/parts/out_parts.hsaco; rm $O/p.bundle
bash ../work/rows/sums.sh $O/parts; python3 -B ../work/rows/regs.py $O/parts/out_parts.hsaco
sed 's/hy41_warm_probe.cpp/hy41_out_parts_probe.cpp/; s#s3/warm_probe#s3/parts_probe#' ../work/s3-warm-build.sh > $O/pb.sh; bash $O/pb.sh
