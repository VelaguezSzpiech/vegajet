W=/srv/dev-bulk/builds/m5n/wins/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 110 $W/v20/vj_m5n_engine --gguf $G --layers 12 --devices 0,1,2 --chunk 4 --prompts $W/suite12.jsonl > $W/suite12.log 2>&1
