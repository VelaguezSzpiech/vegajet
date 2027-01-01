#!/bin/bash
set -eu
export TMPDIR=$PWD/build HOME=$PWD/build HIP_PLATFORM=amd
llvm=/opt/rocm/llvm/bin
for n in "$@"; do
  name=vj_hy41_${n}; out=build/$name; defs=()
  case $n in split_first_walk) defs=(-DVJ_HY_WALK_N=4u -DVJ_HY_WALK_P=1u -DVJ_HY_VGPR=84 -DVJ_HY_NAME=vj_hy41_split_first2_walk4);; esac
  nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++20 -Isource "${defs[@]}" source/ops/kernels/$name.hip -o $out.bundle
  "$llvm/clang-offload-bundler" --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$out.bundle --output=$out.hsaco
  "$llvm/llvm-readelf" -n $out.hsaco > $out.notes
  "$llvm/llvm-objdump" -h -d $out.hsaco > $out.isa
  rg 'name: +vj_|(sgpr|vgpr)(_spill)?_count|fixed_size|kernarg_segment_size' $out.notes
  rg ' \.text |scratch_|s_bfe_i64' $out.isa | head -15
done
