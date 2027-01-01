#!/bin/bash
# Real weights on the simulated card, hard limit LIM, default 5 GB; WAVES bit mask big, middle, RAM. Use: mix/run.sh FORMAT...
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export REAL=1 SIM_WORKERS=3 SIM_NOPAUSE=1
for f in "$@"; do ONLY=$f SUMMARY=$PWD/mix/sim-$f${T:-}.json systemd-run --user --scope -q -p MemoryMax=${LIM:-5G} -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast mix/mix3 pre29/mod > mix/sim-$f${T:-}.log 2>&1; done
grep -E "MEASURED|mix (PASS|FAIL)" mix/sim-*.log
