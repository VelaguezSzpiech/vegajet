B=/srv/dev-bulk/builds/m5n; W=$B/wins/work
timeout 50 $W/wins/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --prompts $W/multi.jsonl > $W/multi.log 2>&1
