B=/srv/dev-bulk/builds/m5n; W=$B/final4/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 60 $W/w1/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 32 --prompts $W/smoke.jsonl > $W/smoke.log 2>&1 || { tail -3 $W/smoke.log; exit 1; }
timeout 215 $W/w1/vj_m5n_engine --gguf $G --devices 0,1,2 --chunk 32 --prompts $W/real.jsonl > $W/real.log 2>&1
