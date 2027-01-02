B=/srv/dev-bulk/builds/m5n; W=$B/wins/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 4"
timeout 40 $W/v26/vj_m5n_engine $E --prompts $W/cells.jsonl > $W/cells.log 2>&1
for k in v23 k_r1 k_b1 k_o11 k_pf0 k_pf22 v24; do sed "s#DUMP#var_$k#" $W/var.jsonl > $W/var_$k.jsonl; timeout 40 $W/v24/vj_m5n_engine $E --kernels $W/$k --prompts $W/var_$k.jsonl > $W/var_$k.log 2>&1 || break; done
timeout 40 $W/v26/vj_m5n_engine $E --spec mtp --draft-test --prompts $W/sixmtp.jsonl > $W/sixmtp.log 2>&1
timeout 40 $W/v26/vj_m5n_engine $E --spec mtp --prompts $W/sixmtp.jsonl > $W/sixmtp_new.log 2>&1
grep -v '"spec"xx' $W/sixmtp.jsonl > $W/sixmtp21.jsonl; timeout 40 $W/v21/vj_m5n_engine $E --spec mtp --prompts $W/sixmtp21.jsonl > $W/sixmtp_old.log 2>&1
