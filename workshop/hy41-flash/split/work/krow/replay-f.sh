#!/bin/bash
# replay-krow.sh K   arms of krow2-run.sh on the CPU with the engine object of the card program, slide K. Log replay-f-K.log
D=/srv/dev/projects/hy41-flash/split; B=/srv/dev-bulk/builds/hy41/split9; O=$B/engf; L=$D/work/krow/replay-f-$1.log; cd $B/wk; date > $L
export TMPDIR=$B; $D/../heavy.sh timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $O/replay_kfd.o >> $L 2>&1 || { tail -5 $L; exit 1; }
g++ $O/obj/{hy41_engine,gguf_reader}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay || exit 1
git log --oneline -1 >> $L; sha256sum $O/obj/hy41_engine.o $O/replay >> $L
cd $D/work/krow; sed -n '/^C=/,/^D=/p' krow2-run.sh > armsm.sh; H=/srv/dev/projects/hy41-flash; G=$H/ref/work/golden; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; . ./armsm.sh
VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=${2:-1} SLIDE_K=$1 CWSR=20930560 MODINDEX=$PWD/index-f.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $H/heavy.sh timeout 1500 $O/replay --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-base137.txt,$O/pack-base137-downsl-gate1-core2-trips2-engram2.txt,$O/pack-raw-engram2-in16.txt,$O/pack-krow16.txt,$O/pack-krow16-one.txt "${D[@]}" --arm $A "${cs[@]}" >> $L 2>&1; echo "rc=$?" >> $L
grep -aE "MEASURED SPEC|ROWS entry|EXACT|address check|QUEUE|CHECK (early|card|kernels|start|odd|launches)|FAULT|FATAL|^rc|rror" $L | cut -c1-330 | tail -40; tail -3 $L | cut -c1-200
