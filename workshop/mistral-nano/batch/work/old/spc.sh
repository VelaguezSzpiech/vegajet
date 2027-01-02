# small model: drafts over 2..4 lanes. l_raw_*.log come from lanes_synth.sh. Runs with known tokens as drafts reach every depth
W=/srv/dev-bulk/builds/m5n/batch/work; C="python3 $W/../src/tests/m5n_fast_emu/lane_requests.py"
E="$W/t4/vj_m5n_engine --gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --devices 0,1,2 --chunk 32 --prompts $W/lanes.jsonl --spec mtp"
eos=$($C eos $W/l_raw_64.log)
for k in 2048 64; do for n in 2 3 4; do for t in s st; do
  $C check $W/l_raw_$k.log $W/${t}_${n}_$k.log > $W/${t}_${n}_$k.check; echo "$t lanes $n topk $k: $(tail -3 $W/${t}_${n}_$k.check | tr '\n' ' ')"; done; done; done
$C check $W/l_raw_64.log $W/st_eos.log $eos > $W/st_eos.check; echo "eos $eos: $(tail -1 $W/st_eos.check)"
