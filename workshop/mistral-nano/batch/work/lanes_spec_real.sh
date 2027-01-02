# real weights: 4 lanes with drafts, at most 1 and at most 3 per chat. r_1.log comes from lanes_real.sh
W=/srv/dev-bulk/builds/m5n/batch/work; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf); C="python3 $W/../src/tests/m5n_fast_emu/lane_requests.py"
[ -s $W/r_1.log ] || { echo "run lanes_real.sh first"; exit 1; }
for k in 1 3; do timeout 140 $W/t4/vj_m5n_engine --gguf $G --devices 0,1,2 --chunk 32 --lanes 4 --spec mtp --max-k $k --prompts $W/real_lanes.jsonl > $W/rs_$k.log 2>&1 || echo "k $k: rc=$?"
$C check $W/r_1.log $W/rs_$k.log > $W/rs_$k.check; echo "max-k $k: $(tail -3 $W/rs_$k.check | tr '\n' ' ')"; done
