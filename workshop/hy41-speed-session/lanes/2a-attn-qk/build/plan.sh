#!/bin/bash
set -eu
export TMPDIR=$PWD/build
python3 -B build/full_rows.py
g++ -std=c++20 -O1 -Isource -Isource/include build/full_rows.cpp -o build/full_rows
arm=$(cut -d@ -f1 ../../../phase1-1229/v3/passive/build/engines/hy41/arm.txt)
export VJ_HY41_INDEP_ATTN=1
for rank in 0 1 2; do build/full_rows "$arm" "$rank"; done >build/full_arm.log
cd source
for t in rmp_plan rows_step; do
    g++ -std=c++20 -O1 -I. -Iinclude tests/test_hy41_${t}.cpp -o ../build/test_$t
    ../build/test_$t
done >../build/regressions.log
