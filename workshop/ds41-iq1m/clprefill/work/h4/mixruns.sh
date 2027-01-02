#!/bin/bash
# Joined gate/up of a middle wave: five launches against the joined kernel with 4 tokens ahead (h4/m); the joined kernel with 2 ahead is in mix/re33-*.log. Real weights, published simulator
cd /srv/dev/projects/ds41-iq1m/clprefill/work; while pgrep -f "bash mix/recheck33.sh|bash h4/proofruns.sh" >/dev/null; do sleep 5; done
export REAL=1 SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=5
for f in q1_0 iq1s iq2xs; do ONLY=$f WAVES=2 SUMMARY=$PWD/h4/m-$f.json systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast mix/mix3 h4/m2 > h4/m-$f.log 2>&1 </dev/null; echo "$f rc=$?"; grep -hE 'bitEq|^mix |FAILED' h4/m-$f.log | cut -c1-200; done
