B=/srv/dev-bulk/builds/m5n; W=$B/wins/work
timeout 330 $W/wins/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --devices 0,1,2 --prompts $W/p64.jsonl > $W/tp3full.log 2>&1
