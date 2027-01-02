#!/bin/bash
# hs.sh OUTDIR FMT FLAGS... : one down kernel, same compiler and flags as dsexp's pack4, from attn/src
set -eu
D=$1; f=$2; shift 2
O=/srv/dev-bulk/builds/hy41/attn/down/hs/$D; mkdir -p $O; n=down$f
case $f in 23) s=iq4xs;; 21) s=iq3s;; 18) s=iq3xxs;; esac
R=/opt/rocm-6.4.1; export ROCM_PATH=$R PATH=$R/bin:$R/llvm/bin:$PATH
cd ${SRC:-/srv/dev/projects/hy41-flash/attn/src}
nice $R/bin/hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -DVJ_HY_FMT=$f -DVJ_HY_DOWN=1 -DVJ_HY_NAME=${KN:-vj_hy41_down_row1}_$s "$@" -o $O/$n.bundle ${KSRC:-ops/kernels/vj_hy41_exp_row1.hip}
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/$n.hsaco --unbundle
rm -f $O/$n.bundle; llvm-objdump -d $O/$n.hsaco > $O/$n.isa
( cd $O; sha256sum $n.hsaco | cut -d' ' -f1 | xargs -I{} echo "{} $(stat -c%s $n.hsaco) $n.hsaco" > SHA256SUMS.$n; cat SHA256SUMS.* > SHA256SUMS )
echo "$D $n $(llvm-readelf --notes $O/$n.hsaco | grep -E 'vgpr_count|vgpr_spill|group_segment_fixed|private_segment_fixed|sgpr_count' | tr -s ' ' | tr '\n' ' ')"
