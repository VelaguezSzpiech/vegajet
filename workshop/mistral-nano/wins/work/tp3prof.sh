B=/srv/dev-bulk/builds/m5n; W=$B/wins/work
timeout 50 $W/wins/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --prompts $B/mtp-prefill/work/p40.jsonl --profile > $W/prof_tp3.log 2>&1
