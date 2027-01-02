W=/srv/dev-bulk/builds/m5n/mtpfast/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 285 $W/t5/vj_m5n_engine --gguf $G --devices 0,1,2 --chunk 32 --shortlist 262144 --prompts $W/liveA.jsonl > $W/liveA.log 2>&1
