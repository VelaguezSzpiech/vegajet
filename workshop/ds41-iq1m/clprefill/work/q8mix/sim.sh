#!/bin/bash
# sim.sh DIR TYPE WAVES : forecast of the probe
cd /srv/dev/projects/ds41-iq1m/clprefill/work; o=$(basename $1)-$2-w$3
SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=7 VJ_ALLOW_GPU=1 ONLY=$2 WAVES=$3 SUMMARY=$PWD/q8mix/sim-$o.json systemd-run --user --scope -q -p MemoryMax=7500M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast q8mix/probe2 pre39/mod $PWD/$1 > q8mix/sim-$o.log 2>&1 </dev/null; echo "$o rc=$?"; grep -hE "^RESULT|^q8mix|^vj_|FAILED" q8mix/sim-$o.log | cut -c1-330
