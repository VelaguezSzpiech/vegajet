W=/srv/dev-bulk/builds/m5n/wins/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 235 $W/v21/vj_m5n_engine --gguf $G --devices 0,1,2 --spec mtp --chunk 4 --prompts $W/mtp40.jsonl > $W/mtp40.log 2>&1
