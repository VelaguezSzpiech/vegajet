#!/bin/bash
# krow4-run.sh NAME   coordinator: arms of krow3 plus the @walk base of krow1b in the same load; code decides, English for exactness
# --spec-conf 0.80 on the PRODUCT of the confidences: fixed by the coordinator at 14:50, before the run. Lane ffn chose 0.90 on tool and de (155 tok/s against 153 at 0.80, DERIVED, flat).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split9/engg; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
P=$C@site@ahead@two
M=@many@attn@rsplit; S=@spec8h; X=$C@site3
F=@exp@share@few@onelist@relay@pair@rmc@walk; G2=@once@rmq@ktrips; E=$S@copy@ram; Q=$C@site@ahead@two@ram@mix@query@last@trips; KO=@k4$M$F$G2@query@last@trips@in16@gate1
Z=$C@site5@k4$M$F; I=$C@site2$KO; J=$C@site3$KO@trips2@soon; N=$C@site4$KO@trips2@soon; A=$Q,$Z$E,$I$E,$J$E,$N$E
cs=(--case code:$G/code.i32:176: --case en:$G/en.i32:64:)
D=(--draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 --rest 1500)
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 50 C within 15 minutes: not started"; exit 6; }
cd $R/split/work/krow; mkdir -p cards
exec $R/card.sh -d "Decoding with drafts: cards start earlier in every round and load code cheaper; yesterday evening, now and new in one load" -p hy41-split-krow4 -c 0,1,2 -t 180 $n -- \
  env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-base137.txt,$O/pack-krow16.txt,$O/pack-krow-sp.txt,$O/pack-krow-attn.txt,$O/pack-k4-walk.txt "${D[@]}" --arm $A "${cs[@]}"
