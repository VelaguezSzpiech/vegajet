#!/bin/sh
set -eu
W=/srv/dev-bulk/builds/m5n/neonprefill/work
M=/srv/dev-bulk/builds/m5n/mtp-prefill/work/synth6m.gguf
E="$W/build_w2/vj_m5n_engine --gguf $M --kernels $W/build_w2 --layers 6 --devices 0,0,0"
ids=$(cat /srv/dev-bulk/builds/m5n/mtp-prefill/work/ids.txt)

echo "=== W2 1-CARD PARITY DUMP (40-tok chunk=32) ==="
rm -rf "$W/got_w2_40"
$E --ids "$ids" -n 1 --chunk 32 --dump "$W/got_w2_40" | grep -E 'VJ_M5N_RESULT|step 0'

echo "=== W2 1-CARD MTP DRAFT-TEST (chunk=32, 100% GPU MTP append!) ==="
$E --prompts /srv/dev-bulk/builds/m5n/mtp-prefill/work/p40.jsonl --chunk 32 --spec mtp --draft-test | grep -E 'VJ_M5N_RESULT|draft-test'

echo "=== W2 1-CARD p512 + p8000 (tests dense + >2048 sparse attn + batched indexer!) ==="
$E --prompts "$W/prompts_bench.jsonl" --chunk 32 | grep VJ_M5N_RESULT
