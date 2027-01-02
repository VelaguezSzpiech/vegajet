#!/bin/bash
# Accuracy run (coordinator 05:38), split into TWO loads so each stays under the 180 s card limit:
#  load 1: plain q8s+stripecore, original seed normal+nudge and varied seed normal+nudge at 200000 and 1000000 -> dump-acc/plain
#  load 2: fused arm (units+iq2) and full arm (+beside@next@send@card) in one load (same units+iq2 packed in place),
#          original and varied seed at 200000 and 1000000 -> dump-acc/multi/e0 (fused), dump-acc/multi/e1 (full)
# report: python3 -B tools/hy41_accuracy_report.py /srv/dev-bulk/builds/hy41/core/dump-acc multi/e0 multi/e1
set -euo pipefail
O=/srv/dev-bulk/builds/hy41/core
ENG=$O/hy41_engine
MOD=$O/mod
MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
TABLE=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00002-of-00002.gguf
SEED=$O/seed-long1200.bin
D=$O/dump-acc
rm -rf "$D"; mkdir -p "$D/plain" "$D/multi"
COMMON=(--model "$MODEL" --table "$TABLE" --mod "$MOD" --context 1048576 --router-bf16 --seed-cache "$SEED" --check-bounds --seed-refill v200)
run() { env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 /srv/dev/projects/hy41-flash/memguard.sh 20 "$@"; }
# load 1: plain q8s+stripecore (original seed normal/nudge, varied seed normal/nudge, both positions)
run "$ENG" "${COMMON[@]}" --arm q8s+stripecore --out "$D/plain" \
  --case-start 200000 --case o200:zeros=1:5:200000 \
  --case-start 200000 --case o200n:zeros=1:5:200000:nudge \
  --case-start 1000000 --case o1m:zeros=1:5:1000000 \
  --case-start 1000000 --case o1mn:zeros=1:5:1000000:nudge \
  --case-start 200000 --case v200:zeros=1:5:200000 \
  --case-start 200000 --case v200n:zeros=1:5:200000:nudge \
  --case-start 1000000 --case v1m:zeros=1:5:1000000 \
  --case-start 1000000 --case v1mn:zeros=1:5:1000000:nudge
# load 2: fused (units+iq2) and full (units+iq2+beside+@next@send@card) in one load, both seeds and positions
FUSED=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+stripecore
FULL="${FUSED}+beside@next@send@card"
run "$ENG" "${COMMON[@]}" --arm "$FUSED,$FULL" --out "$D/multi" \
  --case-start 200000 --case o200:zeros=1:5:200000 \
  --case-start 1000000 --case o1m:zeros=1:5:1000000 \
  --case-start 200000 --case v200:zeros=1:5:200000 \
  --case-start 1000000 --case v1m:zeros=1:5:1000000
