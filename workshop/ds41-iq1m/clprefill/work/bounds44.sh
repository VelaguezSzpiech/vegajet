#!/bin/bash
# bounds.sh: CPU address test of the tile step (no card). Must PASS before a card run after every layout or launch change.
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export TMPDIR=$PWD/tmp; B=${1:-pre10}
nice g++ -std=c++17 -O2 -fopenmp -I ${B}/build/generated -I stg -I stg/include -I stg/tools -I/usr/include/libdrm -o test_bounds44 stg/tests/test_iq_tile_bounds.cpp $(ls $B/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode") -lpthread -ldl && ./test_bounds44 "$PWD/${2:-$B/mod}"
