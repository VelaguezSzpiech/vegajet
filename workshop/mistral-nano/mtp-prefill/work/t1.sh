#!/bin/sh
W=/srv/dev-bulk/builds/m5n/mtp-prefill/work
E="$W/engine-build/vj_m5n_engine --gguf $W/synth6m.gguf --kernels $W/engine-build --layers 6"
ids=$(cat $W/ids.txt)
echo "== chunk8 dump"; $E --ids $ids -n 1 --chunk 8 --dump $W/got40
echo "== raw chunk1"; $E --prompts $W/p40.jsonl | grep VJ_M5N
echo "== raw chunk16"; $E --prompts $W/p40.jsonl --chunk 16 | grep VJ_M5N
echo "== spec draft-test"; $E --prompts $W/p40.jsonl --chunk 16 --spec mtp --draft-test --mtp-probe --dump $W/probe | grep -E 'VJ_M5N|draft-test'
echo "== spec draft-test timing"; $E --prompts $W/p40.jsonl --chunk 16 --spec mtp --draft-test | grep -E 'VJ_M5N|draft-test'
echo "== spec real drafts"; $E --prompts $W/p40.jsonl --chunk 16 --spec mtp | grep -E 'VJ_M5N'
