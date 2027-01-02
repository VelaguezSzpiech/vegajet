#!/bin/sh
set -eu
W=/srv/dev-bulk/builds/m5n/neonprefill/work
M=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf
E="$W/build_base/vj_m5n_engine --gguf $M --kernels $W/build_base --devices 0,1,2"
echo "=== BASELINE REAL 40-BLOCK 3-CARD chunk=32 p512 + p2048 (--profile) ==="
head -n 2 "$W/prompts_bench.jsonl" > "$W/p512_2048.jsonl"
$E --prompts "$W/p512.jsonl" --chunk 32 --profile 2>&1 | grep -E 'rank [012] on device|VJ_M5N_RESULT|profile rank 0|path rank 0|step 0'
