cd /srv/dev-bulk/builds/m5n/release/work/live; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf | head -1)
timeout 80 ../r7/vj_m5n_engine --gguf $G --layers 12 --devices 0,1,2 --chunk 32 --shortlist 262144 --prompts r12.jsonl > r12_r7.log 2> r12_r7.err; echo "r7 rc $?"
