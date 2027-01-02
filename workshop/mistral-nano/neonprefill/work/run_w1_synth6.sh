#!/bin/sh
set -eu
W=/srv/dev-bulk/builds/m5n/neonprefill/work
M=/srv/dev-bulk/builds/m5n/mtp-prefill/work/synth6m.gguf
E="$W/build_w1/vj_m5n_engine --gguf $M --kernels $W/build_w1 --layers 6 --devices 0,1,2"
ids=$(cat /srv/dev-bulk/builds/m5n/mtp-prefill/work/ids.txt)

echo "=== W1 PARITY DUMP (40-tok chunk=32, 6 blocks, 3 cards) ==="
rm -rf "$W/got_w1_40" "$W/got_leg_40"
$E --ids "$ids" -n 1 --chunk 32 --dump "$W/got_w1_40" | grep -E 'VJ_M5N_RESULT|step 0'

echo "=== LEGACY PARITY DUMP (40-tok chunk=32, 6 blocks, 3 cards) ==="
$E --ids "$ids" -n 1 --chunk 32 --legacy-prefill --dump "$W/got_leg_40" | grep -E 'VJ_M5N_RESULT|step 0'

echo "=== W1 MTP SPEC DRAFT-TEST (chunk=32, 6 blocks, 3 cards) ==="
$E --prompts /srv/dev-bulk/builds/m5n/mtp-prefill/work/p40.jsonl --chunk 32 --spec mtp --draft-test | grep -E 'VJ_M5N_RESULT|draft-test'

echo "=== W1 SPEED chunk=32 (p512, p2048, p8000) ==="
$E --prompts "$W/prompts_bench.jsonl" --chunk 32 | grep VJ_M5N_RESULT

echo "=== W1 SPEED chunk=48 (p512, p2048, p8000) ==="
$E --prompts "$W/prompts_bench.jsonl" --chunk 48 | grep VJ_M5N_RESULT

echo "=== W1 SPEED chunk=60 (p512, p2048, p8000) ==="
$E --prompts "$W/prompts_bench.jsonl" --chunk 60 | grep VJ_M5N_RESULT

echo "=== W1 PROFILE chunk=32 p512 ==="
$E --prompts "$W/p512.jsonl" --chunk 32 --profile 2>&1 | grep -E 'VJ_M5N_RESULT|profile rank 0'

echo "=== W1 PROFILE chunk=32 p8000 ==="
$E --prompts "$W/p8000.jsonl" --chunk 32 --profile 2>&1 | grep -E 'VJ_M5N_RESULT|profile rank 0'
