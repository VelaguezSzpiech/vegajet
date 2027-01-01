#!/bin/bash
set -eu
W=$PWD; D=/srv/dev-bulk/builds/hy41/astra; R=$(realpath ../..); export TMPDIR=$D OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1
export ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
for n; do
 if [ "$n" != 21 ]; then
 cd "$W/../src"
 "$R/light.sh" hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off -DVJ_HY_FLAT -DVJ_HY_VGPR=48 -DVJ_HY_CELLS=${n:1:1} -DVJ_HY_ROUTER_CELLS=${n:0:1} ${FLAGS:-} -x hip ops/kernels/vj_hy41_split_last.hip -o $D/$n.b
 clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$D/$n.b --output=$D/$n.hsaco
 llvm-readelf --notes $D/$n.hsaco | grep -E 'vgpr_count|spill|private_seg'
 cd "$W"
 fi
 "$R/sim.sh" timeout 180 python3 -B cells.py "$n"
done
