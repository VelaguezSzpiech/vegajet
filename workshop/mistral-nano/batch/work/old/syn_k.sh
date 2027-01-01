# small bf16 model: single-chat raw ids, then 2, 4, 5 and 8 lanes, at the normal and at a low sparse threshold, and one run with --eos
W=/srv/dev-bulk/builds/m5n/batch/work; C="python3 $W/../src/tests/m5n_fast_emu/lane_requests.py"
E="$W/t4/vj_m5n_engine --gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --devices 0,1,2 --chunk 32 --prompts $W/lanes.jsonl"
for k in $K; do
  timeout 60 $E --dsa-topk $k > $W/l_raw_$k.log 2>&1 || echo "raw $k: rc=$?"
  for n in 2 4 5 8; do timeout 60 $E --dsa-topk $k --lanes $n > $W/l_${n}_$k.log 2>&1 || echo "lanes $n $k: rc=$?"; done
done
