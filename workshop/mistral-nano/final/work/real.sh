W=/srv/dev-bulk/builds/m5n/final/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 270 $W/f2/vj_m5n_engine --gguf $G --devices 0,1,2 --spec mtp --shortlist 262144 --chunk 32 --prompts $W/real.jsonl > $W/real.log 2>&1
