W=/srv/dev-bulk/builds/m5n/wins/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 275 $W/v32/vj_m5n_engine --gguf $G --devices 0,1,2 --spec mtp --shortlist 262144 --chunk 4 --prompts $W/needle.jsonl > $W/needle.log 2>&1
