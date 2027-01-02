#!/bin/bash
# krow2-run.sh NAME   merged state (a54e77ac + k-row pass). T: base137 plain; U: plain step with downsl, engram2 and all short chains; V: the same with @in16; I: passes over 1 to 4 rows, forms of krow1; K: the same with @core2 and @trips2 in its passes of one row. For the coordinator; lane split starts nothing.
# --spec-conf 0.80 on the PRODUCT of the confidences: fixed by the coordinator at 14:50, before the run. Lane ffn chose 0.90 on tool and de (155 tok/s against 153 at 0.80, DERIVED, flat).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split9/engf; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
P=$C@site@ahead@two
M=@many@attn@rsplit; S=@spec8h; X=$C@site3
F=@exp@share@few@onelist@relay@pair@rmc@walk@once@rmq@ktrips; E=$S@copy@ram; T=@ahead@two@ram@mix@query; B0=${C%%@*}; EN=$B0+downsl+engram2@card@lines
U=$EN@site2$T@last@trips@gate1@core2@trips2; V=$EN@site3$T@last@trips@in16@gate1@core2@trips2; I=$C@site4@k4$M$F@query@last@trips@in16@gate1; K=$C@site5@k4$M$F@query@last@trips@in16@gate1@core2@trips2; A=$C@site$T@last@trips,$I$E,$K$E,$U,$V
cs=(--case en:$G/en.i32:192: --case code:$G/code.i32:192:)
D=(--draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 --rest 1500)
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not below 50 C within 15 minutes: not started"; exit 6; }
cd $R/split/work/krow; mkdir -p cards
exec $R/card.sh -d "Decoding with drafts: fewer memory trips and weight reads when several tokens are checked together, English and code, all answers must stay the same" -p hy41-split-krow -c 0,1,2 -t 180 $n -- \
  env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-base137.txt,$O/pack-base137-downsl-gate1-core2-trips2-engram2.txt,$O/pack-raw-engram2-in16.txt,$O/pack-krow16.txt,$O/pack-krow16-one.txt "${D[@]}" --arm $A "${cs[@]}"
