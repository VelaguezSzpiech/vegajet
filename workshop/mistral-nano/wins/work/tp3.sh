B=/srv/dev-bulk/builds/m5n; W=$B/wins/work
timeout 50 $W/wins/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --prompts $W/p64.jsonl 2>&1 | grep -E 'VJ_M5N|engine:|rank' | sed 's/"ids":\[\([0-9,]\{60\}\)[^]]*/"ids":[\1.../'
