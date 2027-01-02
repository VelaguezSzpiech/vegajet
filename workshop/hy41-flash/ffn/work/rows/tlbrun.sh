#!/bin/bash
# tlbrun.sh   private simulator with a page cache per compute unit (entries, cycles of the address unit per miss): does one setting give 59 us for lane12 and leave the others alone?
cd "$(dirname "$(readlink -f "$0")")"; B=/srv/dev-bulk/builds/hy41/ffn
for c in ${CASES:-64:4 64:16 32:4 64:8}; do export TLB_ENTRIES=${c%:*} TLB_MISS=${c#*:}; n=${PRE:-tlb}-${c/:/-}
ONLY="${ONLY:-ffn_in ffn_out}" KS=${KS:-14} ITERS=1 SIM_WORKERS=4 SUMMARY=$PWD/$n.json VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 900 ../../../light.sh $B/simset/tlb/forecast $B/rows/probe $B/join/mod-next ${MODS:-$B/rows/mod} $B/rows/real14.bin > $n.log 2>&1; echo "$c rc $?"; done
