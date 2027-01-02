#!/bin/bash
# build.sh gates | objects FILE... | kernels NAME... | sim SRC   everything into /srv/dev-bulk/builds/hy41/draft2/tp
set -eu
cd /srv/dev/projects/hy41-flash/draft2/src; b=/srv/dev-bulk/builds/hy41/draft2/tp
export TMPDIR=$b OUT=$b ROCM_PATH=/srv/ai/toolchains/therock-7.12; export PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH; mkdir -p $b/{mod,obj}
L=${SH:-../../light.sh}; w=$1; shift
case $w in
gates) $L bash tools/hy41_build.sh gates;;
objects) for f in ${@:-gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner}; do $L g++ -std=c++20 -O1 -w -I. -I$b/cmake/generated -Iinclude -I/usr/include/libdrm -c core/$f.cpp -o $b/obj/$f.o; done;;
kernels) for k in "$@"; do n=vj_hy41_draft_$k; [ $k = base ] && n=vj_kfd_base
  $L hipcc -std=c++20 -O3 -ffp-contract=off -I. -parallel-jobs=1 --offload-arch=gfx906 -DHY41_DRAFT_SEPARATE_APPEND --genco ops/kernels/$n.hip -o $b/$n.bundle
  clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$b/$n.bundle --output=$b/mod/$n.hsaco
  python3 -B tools/vj_strict_gate.py --skip-manifest --gate-bin-dir /srv/dev-bulk/builds/vj-native15-cont-1212/parent/build-gpu --max-vgpr 64 $b/mod/$n.hsaco; done
  (cd $b/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS);;
prog) $L g++ -std=c++20 -O2 -Wall -I. -I$b/cmake/generated -Iinclude -I/usr/include/libdrm $1 $b/obj/*.o -lpthread -ldl -o $b/$(basename $1 .cpp);;
esac
