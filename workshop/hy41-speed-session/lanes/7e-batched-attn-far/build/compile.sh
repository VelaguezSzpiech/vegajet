#!/bin/bash
set -eu
export TMPDIR="$PWD/build" HOME="$PWD/build" HIP_PLATFORM=amd
B=/opt/rocm/llvm/bin
for n in vj_hy41_rmc_win_wide vj_hy41_rmpi_sp_wide; do
 nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++20 -Isource source/ops/kernels/$n.hip -o build/$n.bundle
 "$B/clang-offload-bundler" --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=build/$n.bundle --output=build/$n.hsaco
 "$B/llvm-readelf" -n build/$n.hsaco >build/$n.notes
 "$B/llvm-objdump" -h -d build/$n.hsaco >build/$n.isa
 rg 'name: +vj|vgpr_count|sgpr_count|spill|fixed_size|kernarg_segment_size' build/$n.notes
 rg ' \.text |scratch_|s_bfe_i64' build/$n.isa | head -15
done
