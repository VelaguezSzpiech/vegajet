#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=3
systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 ${SIM:-simc/forecast} h4/dense "$@" 2>&1 | grep -E "RESULT|dense |tile_|FAILED|limit"
