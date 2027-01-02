#!/bin/bash
# Short-context paired run: full arm with and without split_r2, real weights, en and long1200 prompts.
set -euo pipefail
O=/srv/dev-bulk/builds/hy41/core
K=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside
exec env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 /srv/dev/projects/hy41-flash/memguard.sh 20 \
  "$O/hy41_engine" \
  --model /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf \
  --table /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --mod "$O/mod" --context 2048 --router-bf16 \
  --arm "$K@card@send@next,${K}+split_r2@card@send@next,$K@card@send@next,${K}+split_r2@card@send@next" \
  --case en:/srv/dev/projects/hy41-flash/ref/work/golden/en.i32:12: \
  --case long:/srv/dev/projects/hy41-flash/core/work/long1200.i32:12:
