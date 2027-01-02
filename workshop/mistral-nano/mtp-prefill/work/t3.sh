#!/bin/sh
W=/srv/dev-bulk/builds/m5n/mtp-prefill/work
E="$W/engine-build/vj_m5n_engine --gguf $W/synth6m.gguf --kernels $W/engine-build --layers 6"
ids=$(cat $W/ids.txt)
echo "== chunk8 dump"; $E --ids $ids -n 1 --chunk 32 --dump $W/got40b | grep VJ_M5N
echo "== spec draft-test"; $E --prompts $W/p40.jsonl --chunk 16 --spec mtp --draft-test | grep -E 'VJ_M5N|draft-test'
for c in 16 32 64; do echo "== chunk $c"; $E --prompts $W/p512.jsonl --chunk $c | grep VJ_M5N | cut -c1-90; done
echo "== profile chunk 64"; $E --prompts $W/p512.jsonl --chunk 64 --profile 2>&1 | grep -E 'VJ_M5N|profile rank 0' | cut -c1-140
