#!/bin/bash
# parts-sim.sh NAME   ffn_out in two launches against the live kernel in the published simulator: bits, addresses, times
B=/srv/dev-bulk/builds/hy41/ffn; cd /srv/dev/projects/hy41-flash/ffn/work; n=$1; rm -f $n.txt
export ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$B/s3
timeout 2400 ../../sim.sh python3 -B ../../../irongate/sim/record.py --summary $PWD/$n.json --out $PWD/$n.jsonl -- $B/s3/parts_probe $B/join/mod-next $B/s3/parts $B/rows/real14.bin > $n.log 2>&1; echo "rc $?" >> $n.log
{ echo "simulator $(tail -1 ../../../irongate/sim/VERSIONS | cut -d' ' -f1)"; python3 -B rows/per_launch.py $n.jsonl; } > $n.txt
