#!/bin/bash
# Forecast of ffn_out today (2048 columns) against the split form (512 of the summed experts + 512 shared). Waiting for the peers is NOT in it. ../../light.sh ./up4_sim.sh
B=/srv/dev-bulk/builds/hy41/plain2/up4; mkdir -p $B; cd ../src
[ -f $B/k.hsaco ] || { R=/opt/rocm-6.4.1; export ROCM_PATH=$R PATH=$R/bin:$R/llvm/bin:$PATH TMPDIR=$B; hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -DVJ_HY_NB=4 -DVJ_HY_NAME=vj_hy41_q8_row1_nb4 -x hip ops/kernels/vj_hy41_q8_row1.hip -o $B/b && clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$B/b --output=$B/k.hsaco; }
cd ../work; timeout 50 python3 -B up4_sim.py
