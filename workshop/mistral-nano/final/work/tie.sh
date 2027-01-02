W=/srv/dev-bulk/builds/m5n/final/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 180 $W/f2/vj_m5n_engine --gguf $G --devices 0,1,2 --chunk 32 --prompts $W/tie.jsonl > $W/tie.log 2>&1
