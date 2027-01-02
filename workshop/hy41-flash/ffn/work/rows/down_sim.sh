#!/bin/bash
# down_sim.sh NAME [DOWN.bin...]   forecast of the k-row down probe; SIM=std or a private copy (tlb with TLB_ENTRIES, TLB_MISS)
n=$1; shift; B=/srv/dev-bulk/builds/hy41/ffn; cd "$(dirname "$(readlink -f "$0")")"; r=("$@"); [ $# = 0 ] && r=($B/rows/down24.bin $B/rows/down12.bin); f=/srv/dev/projects/irongate/sim; [ "${SIM:-std}" = std ] || f=$B/simset/$SIM
ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 1200 ../../../sim.sh nice -n 15 python3 -B $f/record.py --summary $PWD/$n.json --out $PWD/$n.jsonl -- $B/rows/down_probe $B/join/mod-next ${MODS:-$B/rows/down} "${r[@]}" > $n.log 2>&1; echo "rc $?" >> $n.log
python3 -B per_launch.py $n.jsonl | tee $n.txt
