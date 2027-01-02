W=/srv/dev-bulk/builds/m5n/final4/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf); rm -f $W/nll/*.f32
timeout 180 $W/w3/vj_m5n_engine --gguf $G --devices 0,1,2 --chunk 32 --prompts $W/nll.jsonl > $W/nll.log 2>&1
