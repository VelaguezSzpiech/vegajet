#!/bin/bash
# walk_sim.sh NAME   walk12 and the two cause arms in the published simulator
n=$1; B=/srv/dev-bulk/builds/hy41/ffn; cd "$(dirname "$(readlink -f "$0")")"; f=/srv/dev/projects/irongate/sim; [ "${SIM:-std}" = std ] || { f=$B/simset/$SIM; export RANGES_FILE=$B/rows/ranges-$n.txt TLB_ENTRIES=${TLB_ENTRIES:-48} TLB_MISS=${TLB_MISS:-3}; }
export ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$B/rows ONLY="ffn_in/w ffn_in/8 ffn_in/r"
timeout 1200 ../../../sim.sh python3 -B $f/record.py --summary $PWD/$n.json --out $PWD/$n.jsonl -- $B/rows/probe $B/join/mod-next $B/rows/walk/mod $B/rows/real14.bin > $n.log 2>&1; echo "rc $?" >> $n.log; python3 -B per_launch.py $n.jsonl > $n.txt
