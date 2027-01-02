#!/bin/bash
# Stamped trace of the fused fast arm + stripecore with jitter seed at 200000 and 1000000, 5 steps each (coordinator 05:38 point 2).
set -euo pipefail
O=/srv/dev-bulk/builds/hy41/core
K=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+stripecore
exec env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 /srv/dev/projects/hy41-flash/memguard.sh 20 \
  "$O/hy41_engine" \
  --model /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf \
  --table /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --mod "$O/mod" --context 1048576 --router-bf16 \
  --seed-cache "$O/seed-long1200.bin" --seed-jitter --check-bounds \
  --profile --arm "$K" \
  --case-start 200000 --case p200:zeros=1:5: \
  --case-start 1000000 --case p1m:zeros=1:5:
