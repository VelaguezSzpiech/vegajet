B=/srv/dev-bulk/builds/m5n; W=$B/final5/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 32"
VJ_M5N_SEQ_START=0x3ffffff0 timeout 60 $W/g4/vj_m5n_engine $E --prompts $W/smoke.jsonl > $W/smoke.log 2>&1
timeout 60 $W/g4/vj_m5n_engine $E --spec mtp --prompts $W/smokem.jsonl > $W/smokem.log 2>&1
