#!/bin/bash
# climb9-replay.sh NAME   arms, texts and options of climb9-run.sh on the CPU with the engine object of the card program; JUNK=1: card memory starts as junk. Log climb9-NAME.log
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft2/eng31; cd $R/draft2/work; L=$PWD/climb9-$1.log; . ./climb9-vars.sh; date > $L; sha256sum $O/obj/hy41_engine.o $O/replay $O/k-*.txt >> $L
for i in ${!ENG[@]}; do [ "${ENG[$i]}" = --rest ] && ENG[$((i+1))]=0; done
VJ_HY41_LOAD=fast VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 SLIDE_K=${K:-66} CWSR=20930560 MODINDEX=$R/split/work/dt/index-rt.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/heavy.sh timeout 1500 $O/replay "${ENG[@]}" >> $L 2>&1; echo "rc=$?" >> $L
grep -aE "CHECK JUNK|address check|refused|FAULT|FATAL|FAIL|^rc|rror" $L | cut -c1-260
