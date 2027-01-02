#!/bin/bash
set -eu
W=$PWD; D=/srv/dev-bulk/builds/hy41/astra/down; R=$(realpath ../..); mkdir -p "$D"; export TMPDIR=$D OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1
T=/opt/rocm-6.4.1; export ROCM_PATH=$T PATH=$T/bin:$T/llvm/bin:$PATH
cd ../src
for spec;do
 g=${spec%%_*}; for fmt in ${FMTS:-23 21 18}; do
 n=dp${spec}_$fmt
 "$R/light.sh" "$T/bin/hipcc" --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off -DVJ_HY_VGPR=32 -DVJ_SL_G=$g -DVJ_HY_FMT=$fmt -DVJ_HY_NAME=vj_hy41_$n ${FLAGS:-} -x hip ops/kernels/vj_hy41_down_sl.hip -o $D/$n.b
 clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$D/$n.b --output=$D/$n.hsaco
 echo "$n"; llvm-readelf --notes $D/$n.hsaco | grep -E 'vgpr_count|spill|private_seg'; llvm-objdump -d $D/$n.hsaco >$D/$n.isa
 done
done
cd "$W"
if [ "${BUILD_ONLY:-0}" = 0 ];then "$R/sim.sh" timeout 550 python3 -B down.py "$@";fi
