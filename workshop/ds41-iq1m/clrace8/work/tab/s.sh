#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clrace8/work/tab; export SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=5 SUMMARY=$PWD/$2.json
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $1 > $2.log 2>&1; echo rc=$?; tail -5 $2.log
