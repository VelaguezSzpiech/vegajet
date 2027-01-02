#!/bin/bash
# values for the draft model: the real code must pass, six wrong versions must fail
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export TMPDIR=$PWD/tmp; O=$(ls pre48/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode")
one() { I=$([ $1 = good ] || echo "-I mut/$1"); nice -n19 g++ -std=c++17 -O2 -fopenmp -w -I pre48/build/generated $I -I stg -I stg/include -I stg/tools -I/usr/include/libdrm -o test_taps_$1 mut/test/t.cpp $O -lpthread -ldl 2>&1 | grep -m2 error; echo "$1: $(VJ_TAPS_ONLY=1 systemd-run --user --scope -q -p MemoryMax=3500M taskset -c 0-8,12-20 nice -n19 ./test_taps_$1 $PWD/pre48/mod 2>&1 | grep -E 'draft values' | head -1)"; }
export -f one; export O; echo good shift layer before last card stream | tr ' ' '\n' | xargs -P2 -I{} bash -c 'one {}'
