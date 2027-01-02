B=/srv/dev-bulk/builds/m5n; W=$B/wins/work
timeout 60 $W/v32/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 4 --dsa-topk 32 --prompts $W/sa.jsonl > $W/sa.log 2>&1
