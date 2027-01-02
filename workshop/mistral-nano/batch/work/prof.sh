W=/srv/dev-bulk/builds/m5n
timeout 240 $W/mtpfast/work/t6/vj_m5n_engine --gguf $(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf) --devices 0,1,2 --chunk 32 --shortlist 262144 --prompts $W/batch/work/prof.jsonl > $W/batch/work/prof.log 2>&1
