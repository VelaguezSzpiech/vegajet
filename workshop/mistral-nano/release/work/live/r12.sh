cd /srv/dev-bulk/builds/m5n/release/work/live; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf | head -1)
for i in a b; do echo "{\"id\":\"r7$i\",\"ids\":[1,1010],\"max_new\":65,\"spec\":\"none\"}"; done > r12.jsonl
timeout 80 ../r7/vj_m5n_engine --gguf $G --layers 12 --devices 0,1,2 --chunk 32 --shortlist 262144 --prompts r12.jsonl > r12_r7.log 2> r12_r7.err; echo "r7 rc $?"
grep -v v3_prof /srv/dev-bulk/builds/m5n/neon220/work/v3_ab.jsonl > r12_neon.jsonl
timeout 80 /srv/dev-bulk/builds/m5n/neon220/work/build_opt/vj_m5n_engine --gguf $(dirname $G) --layers 12 --devices 0,1,2 --vram-kernarg --prompts r12_neon.jsonl > r12_v3.log 2>&1; echo "v3 rc $?"
