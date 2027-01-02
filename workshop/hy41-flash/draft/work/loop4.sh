#!/bin/bash
# RUN LINE FOR DRAFT2, not started by lane draft (owner, 12-25 14:10)
# loop4.sh NAME: plain steps, then the same texts with the real draft model after every new token. No speed claim.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft/loop; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two
cs=(--case tool:$G/tool.i32:192:346,359,360 --case code:$G/code.i32:192: --case en:$G/en.i32:192:)
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 60); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && break; m=; sleep 10; done; [ -n "$m" ] || { echo "cards not below 50 C: not started"; exit 6; }
mkdir -p $O/out-$n; cd $R/draft/src
exec $R/card.sh -d "Runs the small draft model after every new word of three texts, once with its 16-bit and once with its 8-bit weights, and counts how many of its guesses are right; the text itself must stay the same" -m trace -c 0,1,2 -t 180 $n -- env VJ_VA_SLIDE=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/${E:-hy41_engine-d} \
  --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-lin.txt \
  --draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --out $O/out-$n --arm $A,$A@draft,$A@draft8 "${cs[@]}"
