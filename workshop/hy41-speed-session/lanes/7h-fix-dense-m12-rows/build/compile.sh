#!/bin/bash
set -eu
cd "$(dirname "$0")/../source"
b=$(realpath ../build)
export TMPDIR="$b/tmp" HOME="$b" HIP_PLATFORM=amd HCC_AMDGPU_TARGET=gfx906 GPU_TARGETS=gfx906
out=$b/$1; shift
mkdir -p "$out"
for k in "$@"; do
 f=vj_hy41_$k
 defs=()
 if [[ $k == rows ]]; then defs=(-DVJ_HY_K=4); fi
 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++20 -fuse-cuid=none "${defs[@]}" -I. ops/kernels/$f.hip -o "$out/$f.bundle"
 /opt/rocm/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$out/$f.bundle" --output="$out/$f.hsaco"
 /opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx906 "$out/$f.hsaco" > "$out/$f.isa"
 /opt/rocm/llvm/bin/llvm-readelf -n -S -s "$out/$f.hsaco" > "$out/$f.meta"
 echo "$f $(grep -c 's_barrier' "$out/$f.isa") barriers"
 grep -E ' (\.text |\.(vgpr_count|sgpr_count|[vs]gpr_spill_count|private_segment_fixed_size|group_segment_fixed_size):)' "$out/$f.meta" | head -8
done
