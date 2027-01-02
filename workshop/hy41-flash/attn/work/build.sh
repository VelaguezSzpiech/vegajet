#!/bin/bash
# build.sh NAME [extra hipcc flags]: ops/kernels/vj_hy41_NAME.hip -> /srv/dev-bulk/builds/hy41/attn/vj_hy41_NAME.hsaco + .isa   (call through ../../heavy.sh)
set -eu; S=${SRC:-/srv/dev/projects/hy41-flash/attn/src}; O=/srv/dev-bulk/builds/hy41/attn; mkdir -p $O; n=vj_hy41_$1; shift
export ROCM_PATH=${ATTN_ROCM:-/opt/rocm-6.4.1}; export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
hipcc --genco --offload-arch=gfx906 -O3 -std=c++17 -ffp-contract=off -fuse-cuid=none -I$S "$@" -o $O/$n.bundle $S/ops/kernels/$n.hip
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/$n.hsaco --unbundle
llvm-objdump -d $O/$n.hsaco > $O/$n.isa
llvm-readelf --notes $O/$n.hsaco | grep -E '\.(vgpr_count|sgpr_count|vgpr_spill|sgpr_spill|group_segment|private_segment|kernarg_segment_size)' | tr -s ' ' | paste -sd' '
python3 -B /srv/dev/projects/hy41-flash/attn/work/check.py $O/$n.hsaco $O/$n.isa
