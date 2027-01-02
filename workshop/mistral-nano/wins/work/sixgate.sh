W=/srv/dev-bulk/builds/m5n/wins/work
timeout 50 $W/v32/vj_m5n_engine --gguf /srv/dev-bulk/builds/m5n/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 4 --spec mtp --draft-test --prompts $W/sixgate.jsonl > $W/sixgate.log 2>&1
