#!/bin/bash
# mk.sh NAME [extra hipcc flags...]: compile one variant file ops/kernels/vj_ds41_iq1m_dense_m6_plain6.hip or argument
set -e
cd "$(dirname "$0")"
src="ops/kernels/vj_ds41_iq1m_dense_m6_plain6.hip"
[ -n "$2" ] && src="$2"
H="nice -n19 /opt/rocm-6.4.1/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I . -I ../../../src"
$H -o ${1}.bundle "$src" 2>${1}.err || { grep -m8 error ${1}.err; exit 1; }
/opt/rocm-6.4.1/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=${1}.bundle --output=${1}.hsaco --unbundle
/opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf --notes ${1}.hsaco | grep -E "\.name:  |vgpr_count|sgpr_count|spill|group_segment|private_seg|kernarg_segment_size" | head -n 40
sha256sum ${1}.hsaco
