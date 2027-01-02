#!/bin/bash
set -eu
p() {
 local dst=$1 src=$2 f=$3
 diff -u --label a/$f --label b/$f "$src/${f##*/}" "$dst/${f##*/}" || [[ $? == 1 ]]
}
for f in ops/kernels/q4/vj_q4_gemv.hip tools/q4/q4_runtime.hpp tests/test_q4_emu.cpp; do
 p draft28 ../src/${f%/*} $f
 done > set28.patch
for f in ops/kernels/q4/vj_q4_gemv.hip tools/q4/q4_runtime.hpp tests/test_q4_emu.cpp; do
 p single28 draft28 $f
 done > out28.patch
p draft28 ../src/ops/kernels/q4 ops/kernels/q4/vj_q4_moe.hip > router28.patch
p q628draft ../src/ops/kernels/q4 ops/kernels/q4/vj_q4_kquant.hip > slots628.patch
p draft28 q628draft ops/kernels/q4/vj_q4_kquant.hip > slots528.patch
