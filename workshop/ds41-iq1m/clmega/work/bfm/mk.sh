#!/bin/bash
# mk.sh: builds multi.hsaco and old.hsaco from src
set -e; cd "$(dirname "$0")"; H="nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I ../../src -I ../../src/include"
for p in multi:vj_ds41_iq1m_bf16_multi old:vj_ds41_iq1m_bf16_m6; do n=${p%%:*}; $H -o $n.bundle ../../src/ops/kernels/${p#*:}.hip 2>$n.err || { grep error $n.err; exit 1; }
/opt/rocm-6.4.1/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.bundle --output=$n.hsaco --unbundle; done
/opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf --notes multi.hsaco | grep -E "\.name:  |vgpr_count|sgpr_count|spill|group_segment|private_seg|kernarg_segment_size|\.symbol"
sha256sum *.hsaco
