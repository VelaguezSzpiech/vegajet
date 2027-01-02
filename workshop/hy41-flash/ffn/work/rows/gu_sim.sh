#!/bin/bash
# gu_sim.sh NAME [GU.bin...]   forecast of the k-row gate/up probe. MODS folder of kernels, SIM=std or tlb (exact buffers, page cache)
n=$1; shift; B=/srv/dev-bulk/builds/hy41/ffn; cd "$(dirname "$(readlink -f "$0")")"; r=("$@"); [ $# = 0 ] && r=($B/rows/gu36.bin); f=/srv/dev/projects/irongate/sim
[ "${SIM:-std}" = std ] || { f=$B/simset/$SIM; export RANGES_FILE=$B/rows/ranges-$n.txt TLB_ENTRIES=${TLB_ENTRIES:-48} TLB_MISS=${TLB_MISS:-3}; }
TMPDIR=$B/rows ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 1500 ../../../sim.sh nice -n 15 python3 -B $f/record.py --summary $PWD/$n.json --out $PWD/$n.jsonl -- $B/rows/gu_probe $B/join/mod-next ${MODS:-$B/rows/gu} "${r[@]}" > $n.log 2>&1; echo "rc $?" >> $n.log
python3 -B per_launch.py $n.jsonl > $n.txt
