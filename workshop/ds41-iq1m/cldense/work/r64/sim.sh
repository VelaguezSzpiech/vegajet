#!/bin/bash
# sim.sh NEW MODES...
cd "$(dirname "$0")"; n=$1; shift
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env SIM_WORKERS=${W:-3} ${P:+SIM_PAR="$P"} SUMMARY=$PWD/$n.json taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $PWD/probe $PWD/old.hsaco $PWD/$n.hsaco "$@" 2>&1 | cut -c1-220
