#!/bin/sh
set -eu
W=/srv/dev-bulk/builds/m5n/neonprefill/work
M=/srv/dev-bulk/builds/m5n/mtp-prefill/work/synth6m.gguf
E="$W/build_w2/vj_m5n_engine --gguf $M --kernels $W/build_w2 --layers 6 --devices 0,1,2"

echo "=== W2 3-CARD SPEED chunk=32,48,60 (p512, p2048, p8000) ==="
$E --prompts "$W/bench_multi.jsonl" --chunk 32 | grep VJ_M5N_RESULT

echo "=== W2 3-CARD MTP DRAFT-TEST + p512 (100% GPU MTP append!) ==="
$E --prompts /srv/dev-bulk/builds/m5n/mtp-prefill/work/p40.jsonl --chunk 32 --spec mtp --draft-test | grep -E 'VJ_M5N_RESULT|draft-test'

echo "=== W2 3-CARD PROFILE chunk=32 p512 + p8000 ==="
$E --prompts "$W/p512.jsonl" --chunk 32 --profile 2>&1 | grep -E 'VJ_M5N_RESULT|profile rank 0|path rank 0'
