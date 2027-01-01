#!/bin/sh
set -eu
W=/srv/dev-bulk/builds/m5n/neonprefill/work
M=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf
E="$W/build_w2/vj_m5n_engine --gguf $M --kernels $W/build_w2 --devices 0,1,2"

echo "=== W2 REAL-40 BENCH + PARITY (cap c1/c32, s2600 >2048 c1/c32/c48, p512/p2048/p8000 x3 at c32/c48/c60) ==="
$E --prompts "$W/real40_bench.jsonl" --chunk 32 | grep VJ_M5N_RESULT
