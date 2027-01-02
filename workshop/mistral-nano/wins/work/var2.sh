B=/srv/dev-bulk/builds/m5n; W=$B/wins/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 4"
for k in v26 v28 k28_b2; do sed "s#DUMP#d_$k#" $W/var2.jsonl > $W/var2_$k.jsonl; timeout 40 $W/v28/vj_m5n_engine $E --kernels $W/$k --prompts $W/var2_$k.jsonl > $W/var2_$k.log 2>&1 || break; done
timeout 40 $W/v28/vj_m5n_engine $E --spec mtp --draft-test --prompts $W/sixmtp.jsonl > $W/sixmtp.log 2>&1
