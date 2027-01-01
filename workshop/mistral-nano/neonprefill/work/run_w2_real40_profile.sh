#!/bin/sh
set -eu
W=/srv/dev-bulk/builds/m5n/neonprefill/work
M=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf
E="$W/build_w2/vj_m5n_engine --gguf $M --kernels $W/build_w2 --devices 0,1,2"

echo "=== W2 REAL-40 PROFILE (p512 + p8000, chunk=32) ==="
$E --prompts "$W/p512.jsonl" --chunk 32 --profile 2>&1 | grep -E 'VJ_M5N_RESULT|profile rank 0|path rank 0'
