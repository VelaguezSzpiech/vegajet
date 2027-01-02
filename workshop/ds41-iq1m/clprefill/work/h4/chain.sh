#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM=simg/forecast; bash h4/real.sh
SUMMARY=$PWD/mix/re-cut.json REAL=1 SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=3 systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 simg/forecast mix/cut3 pre32/mod > mix/re-cut.log 2>&1; grep -E "MEAS|cut |FAILED" mix/re-cut.log
python3 -I h4/sums.py h4/mix
export REAL=1 SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=3
for f in q1_0 iq1s; do SUMMARY=$PWD/h4/mix-$f.json WAVES=2 ONLY=$f systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 simg/forecast mix/mix3 h4/m 2>&1 | grep -E "MEAS|mix |FAILED|limit"; done
