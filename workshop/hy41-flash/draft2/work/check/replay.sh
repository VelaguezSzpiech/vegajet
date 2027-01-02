#!/bin/bash
# replay.sh K   the four arms of rows2/rows3 on the CPU with the engine object of the card program; start address slide K (1 to 127). Log check/replay-rows3-K.log
D=/srv/dev/projects/hy41-flash/draft2; O=/srv/dev-bulk/builds/hy41/draft2/eng2; L=$D/work/check/replay-rows3-$1.log; cd $D/work; date > $L
git -C /srv/dev-bulk/builds/hy41/draft2/w2 log --oneline -1 >> $L; sha256sum $O/obj/hy41_engine.o $O/replay >> $L
sed -n '/^C=/,/^cs=/p' rows2-run.sh > check/arms.sh; R=/srv/dev/projects/hy41-flash; G=$R/ref/work/golden; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; . check/arms.sh
SLIDE_K=$1 CWSR=20930560 MODINDEX=$D/work/check/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/heavy.sh timeout 900 $O/replay --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-lin.txt,$O/pack-rows.txt --profile --profile-case given --arm $A "${cs[@]}" >> $L 2>&1; echo "rc=$?" >> $L
