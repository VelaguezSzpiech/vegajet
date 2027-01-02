B=/srv/dev-bulk/builds/m5n; W=$B/mtpfast/work; E="--gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --devices 0,1,2 --chunk 32"
timeout 80 $W/t4/vj_m5n_engine $E --prompts $W/fast.jsonl > $W/t4.log 2>&1
timeout 80 $W/t4/vj_m5n_engine $E --dsa-topk 64 --prompts $W/fast.jsonl > $W/t4_64.log 2>&1
