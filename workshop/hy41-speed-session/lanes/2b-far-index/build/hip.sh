#!/bin/bash
set -eu
export TMPDIR="$PWD/build" HIP_PLATFORM=amd
L=/opt/rocm/llvm/bin
k=build/vj_hy41_indep_far.hsaco
nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -Isource -Isource/include source/ops/kernels/vj_hy41_indep_far.hip -o "$k"
mv "$k" build/indep.bundle
$L/clang-offload-bundler --type=o --unbundle --input=build/indep.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$k"
$L/llvm-objdump -d --no-show-raw-insn "$k" >build/dis
$L/llvm-objdump -t "$k" >build/symbols
$L/llvm-readobj --notes "$k" >build/notes
rg -w F build/symbols
rg 'name: +vj_|count:|fixed_size:|kernarg_segment_size' build/notes
