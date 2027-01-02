#!/bin/bash
# gap-replay.sh   raw8 bundle with and without @soon on the CPU with the engine of w4. CHK=1: compare arguments and note inputs (distorts the times)
B=/srv/dev-bulk/builds/hy41/draft2; O=$B/gap; R=/srv/dev/projects/hy41-flash; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; cd $R/draft2/work
[ -n "$CHK" ] && export ARG_CHECK=1 INPUT_LOG=$O/inputs${N:-}.txt
H=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64+downsl+engram2@card@lines; T=@ahead@two${RAM-@ram}@mix@query@last@trips@gate1@core2@trips2; L=$O/packs/pack-base137-downsl-gate1-core2-trips2-engram2.txt
VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 SLIDE_K=127 CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 1500 $O/replay --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context ${CTX:-2048} --router-bf16 --code-list $L${ONE-,$L,$L} --arm ${ONE+$H@site$T@soon}${ONE-$H@site$T,$H@site2$T@soon,$H@site3$T} ${CASES:---case en:$G/en.i32:192: --case code:$G/code.i32:192:}
echo rc=$?
