W=/srv/dev-bulk/builds/m5n/mtpfast/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 285 $W/t2/vj_m5n_engine --gguf $G --devices 0,1,2 --chunk 32 --shortlist 262144 --prompts $W/real3.jsonl > $W/real3old.log 2>&1
