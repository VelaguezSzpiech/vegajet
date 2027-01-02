B=/srv/dev-bulk/builds/m5n; W=$B/wins/work
timeout 50 $W/v5/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --prompts $W/short.jsonl --profile > $W/prof5.log 2>&1
timeout 50 $W/v5/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --prompts $W/short.jsonl > $W/noprof5.log 2>&1
