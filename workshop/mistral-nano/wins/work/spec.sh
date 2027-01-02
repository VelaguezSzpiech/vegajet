B=/srv/dev-bulk/builds/m5n; W=$B/mtp-prefill/work; E="$B/wins/work/wins/vj_m5n_engine --gguf $W/synth6m.gguf --layers 6"
echo "== mtp"; $E --prompts $W/p40.jsonl --chunk 16 --spec mtp --draft-test 2>&1 | grep -E 'VJ_M5N|draft-test|engine:'
for c in 16 32; do echo "== prefill chunk $c"; $E --prompts $W/p512.jsonl --chunk $c 2>&1 | grep -E 'VJ_M5N|engine:' | cut -c1-120; done
