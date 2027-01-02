cd /srv/dev-bulk/builds/m5n/release/work/live; G=$(dirname $(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf | head -1))
timeout 80 /srv/dev-bulk/builds/m5n/neon220/work/build_v3/vj_m5n_engine --gguf $G --layers 12 --devices 0,1,2 --vram-kernarg --prompts r12_neon.jsonl > r12_v3fix.log 2>&1; echo "v3 fix rc $?"
