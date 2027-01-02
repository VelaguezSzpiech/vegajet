#!/bin/bash
# sim.sh NEW.hsaco OUT card order
cd "$(dirname "$0")"
timeout ${TO:-560} systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env SIM_WORKERS=3 SIM_MEM_GB=4 SUMMARY=$PWD/$2.json taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $PWD/probe $PWD/../ch/r64.hsaco $PWD/$1.hsaco $3 $4 $5 $6 2>&1 | cut -c1-220 | tail -${N:-7}
