#!/bin/bash
# en3k-run.sh NAME   coordinator: drafted passes, base (entry 4 of krow4b) | engram3 for 1..4 rows | base, in one load; code decides, English for exactness
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/hand-en3k; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
# ARMS
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
F=@card@lines; K=@k4@many@attn@rsplit@exp@share@few@onelist@relay@pair@rmc@walk@once@rmq@ktrips@query@last@trips@in16@gate1@trips2@soon@spec8h@copy@ram
N=$C$F@site4$K; A=$N,$C+engram3$F@site5$K,$N
cs=(--case code:$G/code.i32:176: --case en:$G/en.i32:64:)
D=(--draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 --rest 1500)
L_=$O/pack-base137.txt,$O/pack-krow16.txt,$O/pack-krow-sp.txt,$O/pack-krow-attn.txt,$O/pack-krow-en3.txt
# END
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 50 C within 15 minutes: not started"; exit 6; }
cd $R/draft2/work; mkdir -p cards
exec $R/card.sh -d "Decoding with drafts: the word-memory layers in three steps instead of five when several tokens are checked together, all answers must stay the same" -p decode3-engram3-rows -c 0,1,2 -t 180 $n -- \
  env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $L_ "${D[@]}" --arm $A "${cs[@]}"
