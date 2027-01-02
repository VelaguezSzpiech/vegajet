#!/bin/bash
set -eu
export TMPDIR="$PWD/build"
flags=(-std=c++20 -O2 -march=haswell -ffp-contract=off -Wno-pass-failed -Wno-psabi -DHY41_EMU -DVJ_HY41_STRIPE_INDEX -Isource/tests/hy41_hip_emu -Isource -Isource/include -pthread)
for k in far index indep_far; do
 src=source/ops/kernels/vj_hy41_${k}.hip
 obj=build/${k}.emu.o
 if [[ $src -nt $obj || source/core/hy41_indep_far.hpp -nt $obj || build/parallel.h -nt $obj ]]; then clang++ "${flags[@]}" -include build/parallel.h -x c++ -c "$src" -o "$obj"; fi
done
if [[ -f build/test_indep_far.cpp ]]; then
 clang++ "${flags[@]}" build/test_indep_far.cpp build/*.emu.o -o build/test_indep_far
fi
