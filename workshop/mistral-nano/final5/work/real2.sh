W=/srv/dev-bulk/builds/m5n/final5/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 285 $W/g4/vj_m5n_engine --gguf $G --devices 0,1,2 --spec mtp --shortlist 262144 --chunk 32 --prompts $W/real2.jsonl > $W/real2.log 2>&1
