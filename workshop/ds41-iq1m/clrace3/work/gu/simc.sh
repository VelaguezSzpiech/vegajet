#!/bin/bash
# simc.sh NAME REPS sections...   card_probe on the simulator (wiring check)
cd "$(dirname "$0")"; n=$1; r=$2; shift 2; W=/srv/dev/projects/ds41-iq1m/clrace3/work
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env SIM_WORKERS=3 SIM_MEM_GB=4 nice -n19 taskset -c 0-8,12-20 python3 /srv/dev/projects/irongate/sim/record.py --summary $n.json --out $n.jsonl -- $W/b/c17/card_probe $W/mod/m19gd /srv/dev/projects/ds41-iq1m/clunlock/work/opus/fix $W/gu/routes.txt $r "$@" > $n.log 2>&1; echo "rc=$?" >> $n.log
