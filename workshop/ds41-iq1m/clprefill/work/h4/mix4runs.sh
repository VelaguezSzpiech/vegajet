#!/bin/bash
# Joined gate/up, 2 against 4 tokens ahead, modules of pre35, real weights: middle and big waves
cd /srv/dev/projects/ds41-iq1m/clprefill/work; while pgrep -f "bash b35.sh|bash h4/w4runs.sh" >/dev/null; do sleep 5; done; export TMPDIR=$PWD/tmp
grep -q "^PASS" scr/ends-bounds35.log || { echo "bounds35 without PASS"; exit 1; }
for k in 1280 2048 3072 4096; do cmp pre34/mod/vj_ds41_tile_q5k_${k}_w4.hsaco pre35/mod/vj_ds41_tile_q5k_${k}_w4.hsaco || exit 1; done; echo "attention modules pre35 = pre34"
nice -n19 g++ -std=c++17 -O2 -fopenmp -Ipre35/build/generated -I../src -I../src/include -I../src/tools -I/usr/include/libdrm -o h4/mix4 h4/mix4.cpp $(ls pre35/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode") -lpthread -ldl || exit 1
export SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=7 REAL=1
for j in q1_0:2 iq1s:2 iq2xs:2 q1_0:1 iq1s:1; do f=${j%:*}; w=${j#*:}; o=$f-$([ $w = 1 ] && echo big || echo mid); ONLY=$f WAVES=$w SUMMARY=$PWD/h4/x-$o.json systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast h4/mix4 pre35/mod > h4/x-$o.log 2>&1 </dev/null; echo "$o rc=$?"; grep -hE 'bitEq|^mix |FAILED' h4/x-$o.log | cut -c1-200; done
