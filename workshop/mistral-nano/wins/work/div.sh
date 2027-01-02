W=/srv/dev-bulk/builds/m5n/wins/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 195 $W/v20/vj_m5n_engine --gguf $G --devices 0,1,2 --chunk 4 --prompts $W/suite40.jsonl > $W/suite40.log 2>&1
