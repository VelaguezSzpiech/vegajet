#!/bin/bash
set -eu
cd ../src
O=/srv/dev-bulk/builds/hy41/kexp/emu
for k in ${CASES:-181 180 220 160 230 231 210 211}; do
 echo "== $k"
 t=$O/${PREFIX:-c}$k
 ../../light.sh g++ ${FLAGS:-} -std=c++20 -O1 -w -DHY41_EMU -I. -DTEST_EXP -DVJ_HY_AHEAD=${DEPTH:-1} -DVJ_HY_FMT=${k:0:2} -DVJ_HY_DOWN=${k:2} tests/test_hy41_row1_emu.cpp -o "$t"
 for x in ${SCALES:-1 1e-5}; do ../../light.sh env XSCALE=$x "$t"; done
done
