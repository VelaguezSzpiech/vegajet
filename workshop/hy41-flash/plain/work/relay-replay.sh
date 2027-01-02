#!/bin/bash
# relay-replay.sh K   the arms of relay1-run.sh on the CPU with the engine object of the card program, slide K. Log plain/work/relay-replay-K.log
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/plain/relay; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; L=$R/plain/work/relay-replay-$1.log; cd $R/plain/work; date > $L; sha256sum $O/obj/hy41_engine.o $O/hy41_engine $O/replay >> $L
sed -n '/^C=/,/^D=/p' relay1-run.sh > /srv/dev-bulk/builds/hy41/plain/relay/arms.sh; G=$R/ref/work/golden; . /srv/dev-bulk/builds/hy41/plain/relay/arms.sh
VJ_HY41_EARLY_CHECK=1 SLIDE_K=$1 CWSR=20930560 MODINDEX=$R/plain/work/relay-index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/heavy.sh timeout 580 $O/replay --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-gu64.txt,$O/pack-attn4-relay.txt,$O/pack-attn4.txt --arm $A "${cs[@]}" >> $L 2>&1; echo "rc=$?" >> $L
