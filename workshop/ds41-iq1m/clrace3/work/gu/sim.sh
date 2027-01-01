#!/bin/bash
# sim.sh NAME args of gu_probe after REPS...   forecast with the published simulator, into NAME.log
cd "$(dirname "$0")"; n=$1; f=$2; shift 2
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env SIM_WORKERS=3 SIM_MEM_GB=4 nice -n19 taskset -c 0-8,12-20 python3 /srv/dev/projects/irongate/sim/record.py --summary $n.json --out $n.jsonl -- $PWD/${PROBE:-gu_probe} $PWD/${MOD:-mod} /srv/dev/projects/ds41-iq1m/clunlock/work/opus/fix/$f.bin $PWD/routes.txt 1 "$@" > $n.log 2>&1; echo "rc=$?" >> $n.log
