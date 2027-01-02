#!/bin/bash
# pr/runs.sh "TYPE:WAVE:FOLDER..." after sh/rows.sh: joined gate/up, one row per lane against gate and up per lane, real weights
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export TMPDIR=$PWD/tmp REAL=1 SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=7
while pgrep -f "^bash sh/rows.sh" >/dev/null; do sleep 5; done
for j in $1; do IFS=: read f w d <<< "$j"; o=$f-$w-$d; ONLY=$f WAVES=$w SUMMARY=$PWD/pr/$o.json systemd-run --user --scope -q -p MemoryMax=7G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast pr/pair pre36/mod pr/$d > pr/$o.log 2>&1 </dev/null; echo "$o rc=$?"; grep -hE 'bitEq|^mix |FAILED|_mix.*%' pr/$o.log | cut -c1-200; done
