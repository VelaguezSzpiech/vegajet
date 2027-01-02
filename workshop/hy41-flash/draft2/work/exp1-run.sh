#!/bin/bash
# exp1-run.sh NAME   Merged pass: attention half, then router and choice, then experts; real drafts; last arm traced.
# --spec-conf 0.45 fixed before the run: one row more costs about 2.9 ms (DERIVED), a token about 6.5 ms, so a row pays from a chance of 0.45 on.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft2/eng7; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
P=$C@site@ahead@two; S=@many@attn@spec
A=$P,$C@site3@k4$S,$C@site3@k4@many@attn@rsplit@spec,$C@site3@k4@many@attn@rsplit@exp@spec,$P,$C@site3@k4@many@attn@rsplit@exp
cs=(--case en:$G/en.i32:96:)
D=(--draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.45)
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 50 C within 15 minutes: not started"; exit 6; }
cd $R/draft2/work
exec $R/card.sh -d "First text written with real guesses of the small model, checked four words at a time; the text must stay the same" -p hy41-draft2-krows -c 0,1,2 -t 180 $n -- \
  env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-gu64.txt,$O/pack-rows.txt,$O/pack-attn4.txt "${D[@]}" --profile --profile-case en --arm $A "${cs[@]}"
