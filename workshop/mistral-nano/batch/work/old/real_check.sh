# real weights: 14 prompts, single-chat raw ids and speed, then 4 and 8 lanes
W=/srv/dev-bulk/builds/m5n/batch/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf); C="python3 $W/../src/tests/m5n_fast_emu/lane_requests.py"
for n in 4 8; do $C check $W/r_1.log $W/r_$n.log > $W/r_$n.check; echo "lanes $n: $(tail -2 $W/r_$n.check | tr '\n' ' ')"; done
