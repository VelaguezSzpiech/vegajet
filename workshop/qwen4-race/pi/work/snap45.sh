#!/bin/bash
set -eu
mkdir -p prev45
for file in tools/q4/q4_runtime.hpp tests/test_q4_emu.cpp "ops/kernels/q4/vj_q4_$1.hip"; do
 f=${file##*/}
 test -f prev45/$f || cp ../src/$file prev45/$f
 diff -U2 --label a/$file --label b/$file prev45/$f draft45/$f || test $? = 1
 cp draft45/$f prev45/$f
done
