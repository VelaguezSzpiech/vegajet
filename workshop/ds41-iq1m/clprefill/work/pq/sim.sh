#!/bin/bash
# sim.sh OUT MODS [environment as VAR=value]: probe in the simulator, times in OUT.json
cd "$(dirname "$0")"; o=$1; m=$2; shift 2
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 env SIM_WORKERS=3 SIM_MEM_GB=5 VJ_ALLOW_GPU=1 "$@" SUMMARY=$PWD/$o.json /srv/dev/projects/irongate/sim/forecast $PWD/probe /srv/dev-bulk/builds/ds41-iq1m-clprefill/m2/mods $m > $o.log 2>&1 </dev/null; echo "$o rc=$?"; grep -E "^RESULT|^probe|^vj_|rror" $o.log | cut -c1-200
