#!/bin/bash
# setrun.sh   ffn_in and ffn_out, k = 1 and 4, with the simulator (std) and private copies whose L1 (l1) or L1 and L2 (l1l2) choose the set by plain address bits
cd "$(dirname "$(readlink -f "$0")")"; B=/srv/dev-bulk/builds/hy41/ffn
for v in ${ARMS:-std}; do f=$B/simset/$v/forecast; [ $v = std ] && f=/srv/dev/projects/irongate/sim/forecast
ONLY="${ONLY:-ffn_in ffn_out}" KS=${KS:-14} ITERS=1 SIM_WORKERS=4 SUMMARY=$PWD/${PRE:-set}-$v.json VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 600 ../../../sim.sh $f $B/rows/probe $B/join/mod-next ${MODS:-$B/rows/mod} ${REAL:-$B/rows/real14.bin} > ${PRE:-set}-$v.log 2>&1; echo "$v rc $?"; done
