#!/bin/bash
# few1-run.sh NAME   Small launches, Engram, head and layer 0 once for all rows (@few), gate with one weight read (@share), copied drafts.
# --spec-conf 0.80 on the PRODUCT of the confidences: fixed by the coordinator at 14:50, before the run. Lane ffn chose 0.90 on tool and de (155 tok/s against 153 at 0.80, DERIVED, flat).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft2/eng26; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
P=$C@site@ahead@two
M=@many@attn@rsplit; S=@spec8h; X=$C@site3
T=@ahead@two@ram@mix@query; H=${C%%@*}; D=$H+down64@card@lines; LS=$H+downsl@card@lines; EN=$H+downsl+engram2@card@lines; A=$D@site$T@last@trips,$LS@site2$T@last@trips@gate1@core2@trips2,$EN@site3$T@last@trips@gate1@core2@trips2,$D@site$T@last@trips
Y=$D; Z=@ahead@two@ram@mix@query@last@trips
F=@exp@share@few@onelist@relay@pair@rmc@walk; G2=@once@rmq@ktrips; E=$S@copy@ram; KO=@k4$M$F$G2@query@last@trips@in16@gate1
A=$H+downsl+engram3@card@lines@site4$Z@gate1@t2last@t2qk@in16@soon@t2out@gate32-0,$C@site2$KO@trips2@soon$E,$H+engram3@card@lines@site3$KO@trips2@soon$E,$C@site2$KO@trips2@soon$E,$H+engram3@card@lines@site3$KO@trips2@soon$E,$H+downsl+engram3@card@lines@site4$Z@gate1@t2last@t2qk@in16@soon@t2out@gate32-0
cs=(--case code:$G/code.i32:240: --case en:$G/en.i32:240: --case de:$G/de.i32:160: --case tool:$G/tool.i32:160:)
D=(--draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 --rest 1500)
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -le 58 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not at 58 C or less within 15 minutes: not started"; exit 6; }
cd $R/draft2/work
setsid ./pwlog.sh cards/$n-power.txt < /dev/null > /dev/null 2>&1 &
exec $R/card.sh -d "Speed of the new best versions, plain and with drafts, on four kinds of text (code, English, German, tool calls), all answers must stay the same" -m exact -c 0,1,2 -t 180 $n -- \
  env VJ_HY41_LOAD=fast VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/v-gu53.txt "${D[@]}" --arm $A "${cs[@]}"
