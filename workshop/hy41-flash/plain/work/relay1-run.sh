#!/bin/bash
# relay1-run.sh NAME   FIRST run of the new exchange @relay (coordinator must release it). First ONE pass with four given tokens, then short texts: today's k = 4 arm against the same with @relay, and both with stamps (@mri).
# Program hy41/plain-rows d857c514, folder relay. Lists: FILE for @site (one row), FILE2 for @site2 (relay), FILE3 for @site3 (today).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/plain/relay; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
P=$C@site@ahead@two
M=@many@attn@rsplit@exp; T=$C@site3; N=$C@site2
A=$P,$N@k4$M@relay,$T@k4$M,$N@k3$M@relay,$T@k3$M,$N@k2$M@relay,$T@k2$M,$N@k4$M@relay@mri,$T@k4$M@mri
cs=(--case four:zeros=4:0: --case en:$G/en.i32:48: --case code:$G/code.i32:48:)
D=()
cd $R/plain/work
exec $R/card.sh -d "The three cards exchange their results over a shorter way when several words are checked at once; the texts must stay the same" -p plain-site-relay -c 0,1,2 -t 180 $n -- \
  env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-gu64.txt,$O/pack-attn4-relay.txt,$O/pack-attn4.txt --arm $A "${cs[@]}"
