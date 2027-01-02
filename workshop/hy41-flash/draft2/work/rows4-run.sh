#!/bin/bash
# rows-run.sh NAME   First run of several positions in one pass. One load: base, @k2, @k4, @k3. Every case first tiny (one pass), then a few, then texts; every arm is compared with the base, best logit bits of every position.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft2/eng2; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines
A=$C@site@ahead@two,$C@site2@k2,$C@site2@k4,$C@site2@k3
cs=(--case four:zeros=4:0: --case few:zeros=4:5: --case en:$G/en.i32:24: --case code:$G/code.i32:24: --case given:$R/synth/work/own140.i32:0: --case new:$G/en.i32:110: --case long:$R/draft2/work/long600.i32:8:)
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 50 C within 15 minutes: not started"; exit 6; }
cd $R/draft2/work
exec $R/card.sh -d "Checks that two to four words computed in one pass give exactly the same results as one after the other, on short and long texts" -m exact -c 0,1,2 -t 180 $n -- \
  env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-lin.txt,$O/pack-rows.txt --profile --profile-case given --arm $A "${cs[@]}"
