B=/srv/dev-bulk/builds/m5n; W=$B/final4/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 285 $B/final5/work/g4/vj_m5n_engine --gguf $G --devices 0,1,2 --chunk 32 --prompts $W/nll2.jsonl > $W/nll2.log 2>&1
