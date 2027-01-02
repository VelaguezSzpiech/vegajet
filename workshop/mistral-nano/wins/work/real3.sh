W=/srv/dev-bulk/builds/m5n/wins/work
sh $W/real2.sh v5 --ar-system
G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
timeout 200 $W/v5/vj_m5n_engine --gguf $G --devices 0,1,2 --prompts $W/short.jsonl --ar-system --profile > $W/realprof.log 2>&1
