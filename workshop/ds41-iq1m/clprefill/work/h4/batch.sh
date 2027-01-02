#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clprefill/work
ONLY=q5k_1280 bash h4/run.sh pre32/mod h4/b
export REAL=1 SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=3
for f in q1_0 iq1s; do SUMMARY=$PWD/h4/mix-$f.json WAVES=2 ONLY=$f systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 simc/forecast mix/mix3 h4/m 2>&1 | grep -E "MEAS|mix |FAILED|limit"; done
