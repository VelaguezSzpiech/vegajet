B=/srv/dev-bulk/builds/m5n; W=$B/final/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 32"
timeout 60 $W/f2/vj_m5n_engine $E --prompts $W/smoke.jsonl > $W/smoke.log 2>&1
timeout 45 $W/f2/vj_m5n_engine $E --spec mtp --draft-test --prompts $W/smokem.jsonl > $W/smokem.log 2>&1
