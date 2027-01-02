B=/srv/dev-bulk/builds/m5n; W=$B/mtpfast/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 32"
timeout 80 $W/t1/vj_m5n_engine $E --prompts $W/fast.jsonl > $W/fast.log 2>&1
timeout 80 $W/t1/vj_m5n_engine $E --dsa-topk 64 --prompts $W/fast.jsonl > $W/fast64.log 2>&1
