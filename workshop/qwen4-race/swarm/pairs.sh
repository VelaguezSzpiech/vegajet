#!/bin/bash
# Odd tokens: input from RAM or result of a card? 15 texts, each in two chats, given tokens, all bits compared with the first round. Full cache.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G="--kdir $O/k6 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
for c in on off; do
  x=""; if [ $c = off ]; then x="--off 1"; unset VJ_Q4_HOST_THREADS; else export VJ_Q4_HOST_THREADS=3; fi
  gpuq run --exclusive --wait 7200 --max-sec 420 --stop-on-disconnect --purpose qwen4-pairs-$c --desc "Rare wrong tokens in Qwen4 tonight: wrong input from RAM or wrong result of a card, and which layer (new switches $c)" -- $O/vj_q4_swarm13 $G --max-seq 8192 --cache-gb 2 --secs 5 --sustain 60 --slots 30 --ctx $D/ctx2 --pairs 120 $x --templog $D/log/pr_$c.temps --plan "1:0" > $D/log/pr_$c.log 2>&1
  echo "== switches $c rc $?"; grep -E 'PAIRS|^  card|copies open' $D/log/pr_$c.log | cut -c1-230 | head -45; tail -n1 $D/log/pr_$c.log | cut -c1-250
done
