#!/bin/bash
# Final modules of pre36: old launch against shared unpacking, real Q5_K weights, published simulator. Token counts of the prompt with equal rows (400 per owner, strips 608 + 592)
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export TMPDIR=$PWD/tmp
while ! grep -q "old modules" scr/b36.log; do sleep 3; done; grep -q "^PASS" scr/ends-bounds36.log || { echo "bounds36 without PASS"; exit 1; }
nice -n19 g++ -std=c++17 -O2 -fopenmp -Ipre36/build/generated -I../src -I../src/include -I../src/tools -I/usr/include/libdrm -o sh/fin sh/fin.cpp $(ls pre36/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode") -lpthread -ldl || exit 1
export REAL=1 SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=5
for j in q5k_3072:400 q5k_4096:608 q5k_1280:608 q5k_gu:448 q5k_dn:448 q5k_3072:448 q5k_2048:400; do o=${j%:*}; t=${j#*:}; ONLY=$o TOK=$t SUMMARY=$PWD/sh/f-$o-$t.json systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast sh/fin pre36/mod > sh/f-$o-$t.log 2>&1 </dev/null; echo "$o $t rc=$?"; grep -E "MEASURED|^dense|FAIL|vj_ds41_tile.*%" sh/f-$o-$t.log | cut -c1-160; done
