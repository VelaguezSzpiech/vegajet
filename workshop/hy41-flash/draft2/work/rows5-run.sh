#!/bin/bash
# rows5-run.sh NAME   One load: base, four rows as single launches, four rows merged (out, ffn_out, attention half), base again.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft2/eng; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines
A=$C@site@ahead@two,$C@site2@k4,$C@site3@k4@many@attn,$C@site@ahead@two
cs=(--case new:$G/en.i32:110: --case given:$R/synth/work/own140.i32:0:)   # stage one: about 12 s of steps; long and six texts only if this holds
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 50 C within 15 minutes: not started"; exit 6; }
cd $R/draft2/work
exec $R/card.sh -d "Checks that computing four words in one pass with shared weight reads gives the same words, and how much faster it is" -p hy41-draft2-krows -c 0,1,2 -t 180 $n -- \
  env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-lin.txt,$O/pack-rows.txt,$O/pack-attn4.txt --profile --profile-case given --arm $A "${cs[@]}"
