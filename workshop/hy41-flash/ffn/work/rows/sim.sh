#!/bin/bash
# sim.sh NAME [REAL...]   forecast of the probe on the CPU (no card); log and summary beside this script
n=$1; shift; B=/srv/dev-bulk/builds/hy41/ffn; cd "$(dirname "$(readlink -f "$0")")"; r=("$@"); [ $# = 0 ] && r=($B/rows/real14.bin $B/rows/real9.bin)
ITERS=${ITERS:-1} SIM_WORKERS=4 SUMMARY=$PWD/$n.json VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 ../../../light.sh /srv/dev/projects/irongate/sim/forecast $B/rows/probe $B/join/mod-next ${MODS:-$B/rows/mod} "${r[@]}" > $n.log 2>&1; echo "rc $?" >> $n.log
