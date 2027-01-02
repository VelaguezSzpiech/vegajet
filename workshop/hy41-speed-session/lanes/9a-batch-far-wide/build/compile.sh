#!/bin/bash
set -eu
cd "$(dirname "$0")/../source"
export TMPDIR=$PWD/../build HOME=$PWD/../build HIP_PLATFORM=amd PATH=/opt/rocm/llvm/bin:$PATH
compile() {
  local n=$TMPDIR/vj_hy41_far_${1}_wide
  hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -fuse-cuid=none -std=c++17 -I. -DVJ_WIDE_${1^^} -x hip ops/kernels/vj_hy41_far_wide.hip -o $n.bundle > $n.log 2>&1 || { head -50 $n.log; return 1; }
  clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.bundle --output=$n.hsaco
  llvm-readelf -n $n.hsaco > $n.notes
  llvm-objdump -h -d $n.hsaco > $n.isa
  echo "$1 $(rg 'vgpr_count|spill_count|segment_fixed_size|kernarg_segment_size' $n.notes | xargs) $(rg ' \.text ' $n.isa | head -1)"
}
for k in ${*:-store pack query direct merge gather}; do compile $k & done
wait
