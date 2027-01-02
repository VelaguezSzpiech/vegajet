W=/srv/dev-bulk/builds/m5n/wins/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 270 $W/v30/vj_m5n_engine --gguf $G --devices 0,1,2 --spec mtp --shortlist 262144 --chunk 4 --prompts $W/full29.jsonl > $W/full29.log 2>&1
