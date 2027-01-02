#!/bin/bash
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; cd $T/merge; export TMPDIR=$T/tmp; I="-I$T/gbuild-m/generated -I. -Iinclude -Itools -I/usr/include/libdrm"
g++ -std=c++17 -O2 -fopenmp $I -o $T/m2/t/bounds tests/test_iq_tile_bounds.cpp $(ls $T/m1/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill') -lpthread -ldl 2>&1 | grep error | head
VJ_DEFAULT_ONLY=1 $T/m2/t/bounds $T/m1/mods > $T/m2/default.log 2>&1; echo rc=$?; grep -E "PASS|FAIL|ADDRESS|SHAPE" $T/m2/default.log | tail -4 | cut -c1-500
