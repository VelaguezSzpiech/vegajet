#!/bin/bash
set -eu
export TMPDIR=$PWD ROCM_PATH=$HOME/therock-7.12 HIP_PLATFORM=amd
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
cd src
n=vj_ds41_verify_wob_ar_v6
hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I. -o ../bundle ops/kernels/$n.hip
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=../bundle --output=../hsaco/$n.hsaco --unbundle
/opt/rocm/llvm/bin/llvm-readelf -S -n ../hsaco/$n.hsaco > ../meta
rg ' \.text |\.name: +vj_ds|vgpr_count|spill_count|group_segment_fixed|private_segment_fixed' ../meta
