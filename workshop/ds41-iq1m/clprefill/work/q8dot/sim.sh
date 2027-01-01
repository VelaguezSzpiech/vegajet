#!/bin/bash
# sim.sh DIR NAME TOK: simulated times and values, real weights
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=4 TMPDIR=$PWD/tmp VJ_ALLOW_GPU=1 ONLY=$2 TOK=$3; o=q8dot/sim-$(basename $1)-$2
SUMMARY=$PWD/$o.json systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast q8dot/probe2 pre39/mod $1 > $o.log 2>&1 </dev/null; echo "$1 $2 rc=$?"; grep -E "RESULT|q8dot|^vj_|error|FAIL" $o.log | cut -c1-330
