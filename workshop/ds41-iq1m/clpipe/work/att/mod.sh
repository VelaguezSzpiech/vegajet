#!/bin/bash
# mod.sh NAME PART: one module of tile_ops into att/mod
cd "$(dirname "$0")"; . ../env.sh; C=/opt/rocm-6.4.1; export TMPDIR=$W/tmp
nice -n19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$S -I$S/include -DVJ_TILE_PART=$2 $3 -o tmp_$1.b $S/ops/kernels/vj_ds41_iq1m_tile_ops.hip && $C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp_$1.b --output=mod/vj_ds41_tile_$1.hsaco --unbundle; rm -f tmp_$1.b
$C/lib/llvm/bin/llvm-readelf --notes mod/vj_ds41_tile_$1.hsaco | grep -E "vgpr_count|sgpr_count|private_segment_fixed|group_segment_fixed"
