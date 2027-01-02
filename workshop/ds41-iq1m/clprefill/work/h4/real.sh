#!/bin/bash
# Four tokens ahead against two: real weights, shared simulator with address check, one log and json per product
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=3 REAL=1
for o in q5k_3072 q5k_4096 q5k_2048 q5k_1280; do ONLY=$o SUMMARY=$PWD/h4/sim-$o.json systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 ${SIM:-/srv/dev/projects/irongate/sim/forecast} h4/denser pre32/mod h4/b > h4/sim-$o.log 2>&1; echo "$o rc=$?"; grep -E "RESULT|dense |FAILED|limit" h4/sim-$o.log; done
