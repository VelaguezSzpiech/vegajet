# real weights: 14 prompts, single-chat raw ids and speed, then 4 and 8 lanes
W=/srv/dev-bulk/builds/m5n/batch/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf); C="python3 $W/../src/tests/m5n_fast_emu/lane_requests.py"
for n in ${LANES:-1 4 8}; do timeout 140 $W/t4/vj_m5n_engine --gguf $G --devices 0,1,2 --chunk 32 --lanes $n --prompts $W/real_lanes.jsonl > $W/r_$n.log 2>&1 || echo "lanes $n: rc=$?"; done
for n in 4 8; do $C check $W/r_1.log $W/r_$n.log > $W/r_$n.check; echo "lanes $n: $(tail -2 $W/r_$n.check | tr '\n' ' ')"; done
