# small model: drafts over 2..4 lanes. l_raw_*.log come from lanes_synth.sh. Runs with known tokens as drafts reach every depth
W=/srv/dev-bulk/builds/m5n/batch/work; C="python3 $W/../src/tests/m5n_fast_emu/lane_requests.py"
E="$W/t4/vj_m5n_engine --gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --devices 0,1,2 --chunk 32 --prompts $W/lanes.jsonl --spec mtp"
for k in $K; do for n in 2 3 4; do
  timeout 60 $E --dsa-topk $k --lanes $n --draft-check > $W/s_${n}_$k.log 2>&1 || echo "spec $n $k: rc=$?"
  timeout 60 $E --dsa-topk $k --lanes $n --draft-test > $W/st_${n}_$k.log 2>&1 || echo "spec test $n $k: rc=$?"
done; done
