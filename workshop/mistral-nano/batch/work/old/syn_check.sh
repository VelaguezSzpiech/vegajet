# small bf16 model: single-chat raw ids, then 2, 4, 5 and 8 lanes, at the normal and at a low sparse threshold, and one run with --eos
W=/srv/dev-bulk/builds/m5n/batch/work; C="python3 $W/../src/tests/m5n_fast_emu/lane_requests.py"
E="$W/t4/vj_m5n_engine --gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --devices 0,1,2 --chunk 32 --prompts $W/lanes.jsonl"
eos=$($C eos $W/l_raw_64.log)
for k in 2048 64; do for n in 2 4 5 8; do $C check $W/l_raw_$k.log $W/l_${n}_$k.log > $W/l_${n}_$k.check; echo "lanes $n topk $k: $(tail -2 $W/l_${n}_$k.check | tr '\n' ' ')"; done; done
$C check $W/l_raw_64.log $W/l_eos.log $eos > $W/l_eos.check; echo "eos $eos: $(tail -1 $W/l_eos.check)"
