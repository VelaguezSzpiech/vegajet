#!/bin/bash
# replay34.sh NAME: CPU replay of the @rows8 arm on the edits text (k=8 copied rounds), junk card memory, address check. Log rows8/replay-NAME.log
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft2/eng34; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; D=$R/draft2/work/rows8; cd $R/draft2/work; . ./climb9-vars.sh; L=$D/replay-$1.log
date > $L; sha256sum $O/obj/hy41_engine.o $O/replay $O/k-*.txt >> $L
A="$O8@rows8"   # base arm and rows8 arm in one load
ENG=(--model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16
 --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/k-walk.txt,$O/k-en3-rt.txt,$O/k-exp.txt,$O/k-one.txt
 --draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 --rest 0 --arm "$A" \
 --case edits:$D/../edits.i32:300:)
VJ_HY41_LOAD=fast VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 JUNK=1 SLIDE_K=${K:-66} CWSR=20930560 MODINDEX=$R/split/work/dt/index-rt.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 600 $R/heavy.sh $O/replay "${ENG[@]}" >> $L 2>&1; echo "rc=$?" >> $L
grep -aE "CHECK JUNK|address check|MEASURED ROWS8|SPEC8|MEASURED SPEC|refused|FAULT|FATAL|FAIL|^rc|rror|entry [0-9]:" $L | cut -c1-260
