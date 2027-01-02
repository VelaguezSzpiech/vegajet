#!/bin/bash
# run_en2.sh NAME   One load, three arms: base (@site) | engram2 beside the sites of the layer before (@site2) | engram2l, the same kernels with nothing beside a site (@site2).
# en2b (coordinator, 12-25 13:55): no texts. 110 new tokens twice, the second time with stamps on 20 steps, then 1200 tokens. Order base | engram2l | engram2. Starts below 46 C (en2a was stopped at 82 C junction).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden
n=$1; [[ $n =~ ^en2[a-z0-9]+$ ]] || { echo "run_en2.sh en2NAME"; exit 2; }; D=$O/dumps/$n; mkdir -p $D
grep -qa VJ_VA_SLIDE $O/hy41_engine || { echo "engine without VJ_VA_SLIDE"; exit 3; }
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2
A=$C@card@lines@site@ahead@two,$C+engram2l@card@lines@site2@ahead@two,$C+engram2@card@lines@site2@ahead@two
cs=()
cs+=(--case new:$G/en.i32:110: --case new2:$G/en.i32:110: --case long:$R/core/work/long1200.i32:4: --stamp new2:60:20)
[ "$2" = show ] && { printf '%q ' "${cs[@]}"; echo; exit; }
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 46 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 46 C within 15 minutes: not started"; exit 6; }
echo "start: hottest memory $m C"; cd $R/decode3/work
exec $R/card.sh -d "Measures whether the four table layers get faster when their work is shared by the three cards and runs beside the step before, and where the time of these layers goes" -p decode3-engram2-beside -c 0,1,2 -t 180 $n -- \
  env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/bundle/mod --context 2048 --router-bf16 --out $D --code-list $O/pack-base.txt,$O/pack-en2.txt --arm $A "${cs[@]}"
