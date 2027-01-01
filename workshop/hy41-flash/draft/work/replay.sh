#!/bin/bash
# loop1.sh NAME: plain steps, then the same texts with the real draft model after every new token. No speed claim.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft/loop; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two
cs=(--case tool:$G/tool.i32:${GEN:-24}:${AT:-} --case code:$G/code.i32:${GEN:-24}: --case en:$G/en.i32:${GEN:-24}:)
cd $R/draft/src
mkdir -p $O/out-replay; exec env -u VJ_ALLOW_GPU SLIDE_K=${SLIDE_K:-0} CWSR=20930560 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $O/replay \
  --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-lin.txt \
  --draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors ${Q8:+--draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors} --out $O/out-replay --arm ${ARMS:-$A,$A@draft} "${cs[@]}"
