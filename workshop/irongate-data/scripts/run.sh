#!/bin/bash
# run.sh COMMAND...  every heavy step of clrule: 5 GB limit, processors of the lanes, lowest priority
exec systemd-run --user --scope -q -p MemoryMax=${MEM:-5G} -p MemorySwapMax=0 nice -n 19 taskset -c 0-8,12-20 env SIM_NOPAUSE=1 "$@"
