#!/bin/bash
# Runs ONE part of the accuracy run (load1 = plain, load2 = fused+full) so the two loads can be two card jobs if the queue is tight.
# Usage: run_accuracy_load.sh 1|2   (run_accuracy.sh runs both in one job: ~140 s, under the 180 s limit)
set -euo pipefail
O=/srv/dev-bulk/builds/hy41/core
ENG=$O/hy41_engine; MOD=$O/mod
MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
TABLE=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00002-of-00002.gguf
SEED=$O/seed-long1200.bin; D=$O/dump-acc; mkdir -p "$D/plain" "$D/multi"
COMMON=(--model "$MODEL" --table "$TABLE" --mod "$MOD" --context 1048576 --router-bf16 --seed-cache "$SEED" --check-bounds --seed-refill v200)
run() { env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 /srv/dev/projects/hy41-flash/memguard.sh 20 "$@"; }
case "${1:-}" in
1) run "$ENG" "${COMMON[@]}" --arm q8s+stripecore --out "$D/plain" \
  --case-start 200000 --case o200:zeros=1:5:200000 --case-start 200000 --case o200n:zeros=1:5:200000:nudge \
  --case-start 1000000 --case o1m:zeros=1:5:1000000 --case-start 1000000 --case o1mn:zeros=1:5:1000000:nudge \
  --case-start 200000 --case v200:zeros=1:5:200000 --case-start 200000 --case v200n:zeros=1:5:200000:nudge \
  --case-start 1000000 --case v1m:zeros=1:5:1000000 --case-start 1000000 --case v1mn:zeros=1:5:1000000:nudge;;
2) FUSED=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+stripecore; FULL="${FUSED}+beside@next@send@card"
  run "$ENG" "${COMMON[@]}" --arm "$FUSED,$FULL" --out "$D/multi" \
  --case-start 200000 --case o200:zeros=1:5:200000 --case-start 1000000 --case o1m:zeros=1:5:1000000 \
  --case-start 200000 --case v200:zeros=1:5:200000 --case-start 1000000 --case v1m:zeros=1:5:1000000;;
*) echo "usage: $0 1|2"; exit 2;;
esac
