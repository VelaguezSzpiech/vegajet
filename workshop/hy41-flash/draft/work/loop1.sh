#!/bin/bash
# loop1.sh NAME: plain steps, then the same texts with the real draft model after every new token. No speed claim.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft/loop; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two
cs=(--case few:zeros=1:5:); for c in en:$G/en.i32:192: de:$G/de.i32:192: code:$G/code.i32:192: tool:$G/tool.i32:192: own:$R/synth/work/own140.i32:192: long:$R/core/work/long1200.i32:192:; do cs+=(--case $c); done
cd $R/draft/src
exec $R/card.sh -d "Runs the small draft model after every new word of six texts and counts how many of its guesses are right; the text itself must stay the same" -m trace -c 0,1,2 -t 180 $n -- env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/${E:-hy41_engine-a} \
  --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-lin.txt \
  --draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --arm $A,$A@draft "${cs[@]}"
