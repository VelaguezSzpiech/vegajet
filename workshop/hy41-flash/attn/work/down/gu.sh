#!/bin/bash
# gu.sh ready|row1 "FMTS": gate/up with or without the arrival, dsexp's flags
set -eu
K=$1; O=/srv/dev-bulk/builds/hy41/attn/down/hs/gu_$K; mkdir -p $O; R=/opt/rocm-6.4.1; export ROCM_PATH=$R PATH=$R/bin:$R/llvm/bin:$PATH
cd /srv/dev/projects/hy41-flash/attn/src
src=ops/kernels/vj_hy41_gu_$K.hip; [ $K != row1 ] || src=ops/kernels/vj_hy41_exp_row1.hip
for f in $2; do x=; case $f in 23) s=iq4xs;; 21) s=iq3s;; 18) s=iq3xxs;; 16) s=iq2xxs;; 22) s=iq2s; x=-DVJ_HY_IQ2_DICT;; esac
 [ $K != pull ] || x="$x -mllvm -amdgpu-atomic-optimizer-strategy=None"
 [ $K != row1 ] || x="$x -DVJ_HY_DOWN=0"
 ../../light.sh $R/bin/hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -DVJ_HY_FMT=$f -DVJ_HY_AHEAD=1 -DVJ_HY_VGPR=48 $x -DVJ_HY_NAME=vj_hy41_gu_${K}_$s -o $O/$s.bundle $src
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$s.bundle --output=$O/$s.hsaco --unbundle; rm $O/$s.bundle; llvm-objdump -d $O/$s.hsaco > $O/$s.isa
 echo "gu_$K $s $(llvm-readelf --notes $O/$s.hsaco | grep -E 'vgpr_count|vgpr_spill|group_segment_fixed|private_segment_fixed' | tr -s ' ' | tr '\n' ' ')"
done
cd $O; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS
