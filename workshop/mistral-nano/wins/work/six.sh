# 6 synthetic blocks: suite of settings, one load
B=/srv/dev-bulk/builds/m5n; W=$B/wins/work
timeout 80 $W/v20/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 4 --prompts $W/six.jsonl > $W/six.log 2>&1
