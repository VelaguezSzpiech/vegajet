#!/bin/sh
set -eu
W=/srv/dev-bulk/builds/m5n/neonprefill/work
E="$W/build_base/vj_m5n_engine --gguf /srv/dev-bulk/builds/m5n/mtp-prefill/work/synth6m.gguf --kernels $W/build_base --layers 6 --devices 0,1,2"
head -n 1 "$W/prompts_bench.jsonl" > "$W/p512.jsonl"
head -n 2 "$W/prompts_bench.jsonl" | tail -n 1 > "$W/p2048.jsonl"
tail -n 1 "$W/prompts_bench.jsonl" > "$W/p8000.jsonl"

echo "=== BASELINE SYNTH6 3-CARD chunk=32 (512, 2048, 8000) ==="
$E --prompts "$W/prompts_bench.jsonl" --chunk 32 | grep VJ_M5N_RESULT

echo "=== BASELINE SYNTH6 3-CARD chunk=32 PROFILE p512 ==="
$E --prompts "$W/p512.jsonl" --chunk 32 --profile 2>&1 | grep -E 'VJ_M5N_RESULT|profile rank 0|path rank 0'

echo "=== BASELINE SYNTH6 3-CARD chunk=32 PROFILE p8000 (sparse >2048) ==="
$E --prompts "$W/p8000.jsonl" --chunk 32 --profile 2>&1 | grep -E 'VJ_M5N_RESULT|profile rank 0|path rank 0'
