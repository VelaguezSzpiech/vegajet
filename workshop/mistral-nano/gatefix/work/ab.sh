B=/srv/dev-bulk/builds/m5n; W=$B/gatefix/work; n=0
for g in g1 g2 g2 g1; do n=$((n+1)); timeout 45 $W/$g/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 32 --spec mtp --prompts $W/ab.jsonl > $W/ab$n.$g.log 2>&1; done
