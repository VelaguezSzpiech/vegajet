#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/draft/src
b=/srv/dev-bulk/builds/hy41/draft/next
export TMPDIR=$b ROCM_PATH=/srv/ai/toolchains/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
mkdir -p $b
case $1 in
gate) ${SH:-../../light.sh} hipcc -std=c++20 -O3 -ffp-contract=off -I. -parallel-jobs=1 --offload-arch=gfx906 --genco ops/kernels/vj_hy41_draft_l.hip -o $b/l.bundle
 $ROCM_PATH/lib/llvm/bin/clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$b/l.bundle --output=$b/l.hsaco
 python3 -B tools/vj_strict_gate.py --skip-manifest --gate-bin-dir /srv/dev-bulk/builds/vj-native15-cont-1212/parent/build-gpu --max-vgpr 64 $b/l.hsaco;;
emu) ${SH:-../../light.sh} g++ -std=c++20 -O2 -DHY41_EMU -I. ../work/test_mm7l.cpp -o $b/test_mm7l
 $b/test_mm7l;;
*) exit 2;;
esac
