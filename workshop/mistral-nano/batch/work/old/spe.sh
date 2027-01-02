# small model: drafts over 2..4 lanes. l_raw_*.log come from lanes_synth.sh. Runs with known tokens as drafts reach every depth
W=/srv/dev-bulk/builds/m5n/batch/work; C="python3 $W/../src/tests/m5n_fast_emu/lane_requests.py"
E="$W/t4/vj_m5n_engine --gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --devices 0,1,2 --chunk 32 --prompts $W/lanes.jsonl --spec mtp"
eos=$($C eos $W/l_raw_64.log); timeout 60 $E --dsa-topk 64 --lanes 4 --draft-test --eos $eos > $W/st_eos.log 2>&1 || echo "eos: rc=$?"
