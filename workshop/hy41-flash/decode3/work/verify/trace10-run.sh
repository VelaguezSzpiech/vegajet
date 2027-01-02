#!/bin/bash
# trace10-run.sh NAME ENGINE_FOLDER   Attention of 4, 3, 2 rows with gate and core in two launches (@apart), stamped; last entry as today. ENGINE_FOLDER: an engine with @apart. From draft2/work/climb5-run.sh; other: A, cs, D, the code lists, --profile, -m trace. REPLAY=1: flow and addresses on the CPU, no cards.
# No draft model: the passes take the tokens of entry 0 as drafts (every fifth one spoiled), so nearly every pass has the full number of rows. Every second one has stamps, every fourth notes the experts.
R=/srv/dev/projects/hy41-flash; O=${2:?folder of an engine with @apart}; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
P=$C@site@ahead@two
M=@many@attn@rsplit; S=@spec8h; X=$C@site3
T=@ahead@two@ram@mix@query; H=${C%%@*}; D=$H+down64@card@lines; LS=$H+downsl@card@lines; EN=$H+downsl+engram2@card@lines; A=$D@site$T@last@trips,$LS@site2$T@last@trips@gate1@core2@trips2,$EN@site3$T@last@trips@gate1@core2@trips2,$D@site$T@last@trips
Y=$D; Z=@ahead@two@ram@mix@query@last@trips
F=@exp@share@few@onelist@relay@pair@rmc@walk; G2=@once@rmq@ktrips; E=$S@copy@ram; KO=@k4$M$F$G2@query@last@trips@in16@gate1
RAW=$H+downsl+engram3@card@lines@site3$Z@gate1@t2last@t2qk@in16@soon@t2out@gate32-0
KR() { echo "$H+engram3@card@lines@site2@k$1$M$F$G2@query@last@trips@in16@gate1@trips2@soon@ram@mri"; }
A=$RAW,$(KR 4)@apart,$(KR 3)@apart,$(KR 2)@apart,$(KR 4)
cs=(--case code:$G/code.i32:240: --case en:$G/en.i32:240:)
D=(--rest 1500)
X=(--model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/one-base.txt,$O/k-en3.txt,$O/v-gu53.txt "${D[@]}" --arm $A)
[ -z "$REPLAY" ] || { MODINDEX=$R/decode3/work/draftstep/index.txt VJ_HY41_LOAD=fast VJ_HY41_RAM_MAP=1 SLIDE_K=127 CWSR=20930560 VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 exec $R/heavy.sh timeout 1500 $O/replay "${X[@]}" --case code:$G/code.i32:48:; }
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -le 58 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not at 58 C or less within 15 minutes: not started"; exit 6; }
cd $R/draft2/work
setsid ./pwlog.sh cards/$n-power.txt < /dev/null > /dev/null 2>&1 &
exec $R/card.sh -d "What the two halves of the attention step take on the cards when several tokens are checked together, to find why it is slower than forecast" -m trace -c 0,1,2 -t 180 $n -- \
  env VJ_HY41_LOAD=fast VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine "${X[@]}" "${cs[@]}"
