#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/draft/src
b=/srv/dev-bulk/builds/hy41/draft/tp
export TMPDIR=$b OUT=$b ROCM_PATH=/srv/ai/toolchains/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
mkdir -p $b/{mod,obj}
case $1 in
gates) ${SH:-../../light.sh} bash tools/hy41_build.sh gates;;
objects) shift; for f in "$@"; do
  ${SH:-../../light.sh} g++ -std=c++20 -O1 -w -I. -I$b/cmake/generated -Iinclude -I/usr/include/libdrm -c core/$f.cpp -o $b/obj/$f.o
done;;
probe) ${SH:-../../light.sh} g++ -std=c++20 -O2 -Wall -I. -I$b/cmake/generated -Iinclude -I/usr/include/libdrm tools/hy41_draft_block.cpp $b/obj/*.o -lpthread -ldl -o $b/probe;;
kernels) shift; for k in "$@"; do
 name=vj_hy41_draft_$k; if [ "$k" = base ]; then name=vj_kfd_base; fi
 src=ops/kernels/$name.hip
 ${SH:-../../light.sh} timeout 600 hipcc -std=c++20 -O3 -ffp-contract=off -I. -parallel-jobs=1 --offload-arch=gfx906 -DHY41_DRAFT_SEPARATE_APPEND --genco $src -o $b/$name.bundle
 $ROCM_PATH/lib/llvm/bin/clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$b/$name.bundle --output=$b/mod/$name.hsaco
 # attn7 is the legacy plain baseline (75 VGPR, 0 spills, 64848 B LDS = one workgroup per CU, so the
 # 64-VGPR occupancy threshold cannot change occupancy); it has the waiver in hsaco_gates.txt.
 vg=64; [ "$k" = attn ] && vg=76
 python3 -B tools/vj_strict_gate.py --skip-manifest --gate-bin-dir /srv/dev-bulk/builds/hy41/draft/gatebin --max-vgpr $vg $b/mod/$name.hsaco
done
(cd $b/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS);;
*) exit 2;;
esac
