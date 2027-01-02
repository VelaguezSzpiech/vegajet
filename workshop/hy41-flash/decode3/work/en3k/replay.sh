#!/bin/bash
# replay.sh K [1|0]   arms of en3k-run.sh on the CPU with the engine object of the card program (slide K; 1: lists built early compared with lists built in the pass). Log replay-K-x.log
B=/srv/dev-bulk/builds/hy41; E=$B/decode3/en3k; O=$E/eng; H=/srv/dev/projects/hy41-flash; W=$H/decode3/work/en3k; L=$W/replay-$1-${2:-1}.log; cd $B/decode3/w-en3k; date > $L; export TMPDIR=$E
$H/heavy.sh g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $O/replay_kfd.o >> $L 2>&1 || { tail -5 $L; exit 1; }
g++ $O/obj/{hy41_engine,gguf_reader}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay || exit 1; sha256sum $O/obj/hy41_engine.o >> $L
R=$H; sed -n '/^# ARMS/,/^# END/p' $W/en3k-run.sh > $W/arms.sh; G=$H/ref/work/golden; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; O2=$O; O=$B/decode3/hand-en3k; . $W/arms.sh
{ cat $H/split/work/krow/index-f.txt; cat $O/modules.txt; } | sort -u > $W/index.txt; [ "${2:-1}" = 0 ] || export VJ_HY41_EARLY_CHECK=1
VJ_HY41_RAM_MAP=1 SLIDE_K=$1 CWSR=20930560 MODINDEX=$W/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $H/heavy.sh timeout 1500 $O2/replay --model $M/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $M/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $L_ "${D[@]}" --arm $A "${cs[@]}" >> $L 2>&1; echo "rc=$?" >> $L
grep -aE "MEASURED SPEC entry|EXACT|address check|CHECK (early|card|kernels|start|odd|launches)|FAULT|FATAL|^rc|rror" $L | cut -c1-330 | tail -30; tail -3 $L | cut -c1-300
