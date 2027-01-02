#!/bin/bash
# Output product and router of arm 3a with the right Q5_K layout, published simulator, one log each
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export REAL=1 SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=5
for o in q5k_2048 bf16_5120 q5k_3072; do ONLY=$o SUMMARY=$PWD/mix/re-cut-$o.json systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast mix/cut3 pre33/mod > mix/re-cut-$o.log 2>&1 </dev/null; echo "$o rc=$?"; grep -E "MEAS|cut |FAILED|WARN" mix/re-cut-$o.log | cut -c1-200; done
