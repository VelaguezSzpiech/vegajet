#!/bin/bash
# replay7.sh K   arms of spec1 on the CPU with the engine object of the card program, slide K. Log check/replay-exp1-K.log
D=/srv/dev/projects/hy41-flash/draft2; B=/srv/dev-bulk/builds/hy41/draft2; O=$B/eng7; L=$D/work/check/replay-exp1-$1.log; cd $B/w2; date > $L
git log --oneline -1 >> $L; sha256sum $O/obj/hy41_engine.o $O/replay >> $L
cd $D/work; sed -n '/^C=/,/^D=/p' exp1-run.sh > check/arms8.sh; R=/srv/dev/projects/hy41-flash; G=$R/ref/work/golden; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; . check/arms8.sh
VJ_HY41_EARLY_CHECK=${2:-1} SLIDE_K=$1 CWSR=20930560 MODINDEX=$PWD/check/index7.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/heavy.sh timeout 900 $O/replay --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-gu64.txt,$O/pack-rows.txt,$O/pack-attn4.txt "${D[@]}" --profile --profile-case en --arm $A "${cs[@]}" >> $L 2>&1; echo "rc=$?" >> $L
grep -aE "MEASURED SPEC|ROWS entry|EXACT|address check|QUEUE|CHECK (early|card|kernels|start|odd|launches)|FAULT|FATAL|^rc|rror" $L | cut -c1-330 | tail -40; tail -3 $L | cut -c1-200
