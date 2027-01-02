#!/bin/bash
# simd.sh NAME REPS sections...   card_probe on the simulator, in one of the shared simulation slots
cd "$(dirname "$0")"; n=$1; r=$2; shift 2; P=/srv/dev/projects/ds41-iq1m; W=$P/clrace3/work; S=$(cat $P/SIM_SLOTS)
while :; do for s in $(seq $S); do exec 9>>$P/.sim$s.lock; flock -n 9 && break 2; done; sleep 1; done
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env SIM_WORKERS=3 SIM_MEM_GB=4 nice -n19 taskset -c 0-8,12-20 python3 /srv/dev/projects/irongate/sim/record.py --summary $n.json --out $n.jsonl -- $W/b/c18/card_probe $W/mod/m20dt $P/clunlock/work/opus/fix $W/gu/routes.txt $r "$@" > $n.log 2>&1; echo "rc=$?" >> $n.log
