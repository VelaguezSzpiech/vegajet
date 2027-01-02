#!/bin/bash
set -eu
export TMPDIR=$PWD/build
if [[ $# == 0 ]]; then
hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -Isource -Isource/include source/ops/kernels/vj_hy41_indep_attn.hip -o build/vj_hy41_indep_attn.hsaco 2>build/hipcc.log || { head -50 build/hipcc.log; exit 1; }
fi
L=/opt/rocm/llvm/bin
h=build/vj_hy41_indep_attn.hsaco
mv "$h" build/indep.bundle
$L/clang-offload-bundler --unbundle --type=o --input=build/indep.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$h"
$L/llvm-objdump --arch-name=amdgcn --mcpu=gfx906 --disassemble --headers "$h" >build/isa.txt
$L/llvm-readelf -n "$h" >build/metadata.txt
$L/llvm-readelf -s "$h" >build/symbols.txt
grep -E 'vgpr_count|sgpr_spill|vgpr_spill|segment_fixed_size|\.name: +vj_' build/metadata.txt
grep FUNC build/symbols.txt |head -9
