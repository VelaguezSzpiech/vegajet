#!/bin/sh
W=/srv/dev-bulk/builds/m5n/mtp-prefill/work
E="$W/engine-build/vj_m5n_engine --gguf $W/synth6m.gguf --kernels $W/engine-build --layers 6"
for c in 1 4 16 64; do echo "== chunk $c"; $E --prompts $W/p512.jsonl --chunk $c | grep VJ_M5N | cut -c1-90; done
for c in 16 64; do echo "== profile chunk $c"; $E --prompts $W/p512.jsonl --chunk $c --profile 2>&1 | grep -E 'VJ_M5N|profile rank 0' | cut -c1-140; done
