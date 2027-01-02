#!/bin/bash
# The modules that the card gets: pre34/mod q5k_* against q5k_*_w4, real weights, published simulator, strips of the 1,200-token prompt
cd /srv/dev/projects/ds41-iq1m/clprefill/work; while pgrep -f "bash b34.sh|bash h4/mixruns.sh" >/dev/null; do sleep 5; done; export TMPDIR=$PWD/tmp
grep -q "^PASS" scr/ends-bounds34.log || { echo "bounds34 without PASS"; exit 1; }
nice -n19 g++ -std=c++17 -O2 -fopenmp -Ipre34/build/generated -I../src -I../src/include -I../src/tools -I/usr/include/libdrm -o h4/dn34 h4/dn.cpp $(ls pre34/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode") -lpthread -ldl || exit 1
export SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=4 REAL=1 SUFFIX=_w4
for j in q5k_3072:448 q5k_4096:608 q5k_1280:608 q5k_2048:448; do o=${j%:*}; t=${j#*:}; ONLY=$o TOK=$t SUMMARY=$PWD/h4/w-$o.json systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast h4/dn34 pre34/mod pre34/mod > h4/w-$o.log 2>&1 </dev/null; echo "$o $t rc=$?"; grep -E "RESULT|dense |FAILED" h4/w-$o.log | cut -c1-200; done
