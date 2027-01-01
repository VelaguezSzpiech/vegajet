#!/bin/bash
# deft.sh NAME [INCLUDE]: the default section of the bounds test of merge/, objects and modules of m2; INCLUDE first (mutants of a header)
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; N=$1; D=$T/mut/$N; mkdir -p $D; cd $T/merge; export TMPDIR=$T/tmp
g++ -std=c++17 -O1 -fopenmp ${2:+-I$2} -I$T/gbuild-m/generated -I. -Iinclude -Itools -I/usr/include/libdrm -o $D/bounds tests/test_iq_tile_bounds.cpp $(ls $T/m2/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill') -lpthread -ldl > $D/build.log 2>&1 || { echo "$N BUILD FAILED: $(grep -m3 error $D/build.log)"; exit 2; }
VJ_DEFAULT_ONLY=1 $D/bounds $T/m2/mods > $D/log 2>&1; r=$?; rm -f $D/bounds; echo "$N rc=$r $(grep -E 'PASS default|FAIL' $D/log | tail -1 | cut -c1-330)"; exit $r
