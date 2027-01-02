#!/bin/bash
# 30 equal chats must have equal score bits in every row of every step; the first difference names card and layer.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G="--kdir $O/k6 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
export VJ_Q4_HOST_THREADS=3
for c in split packed full; do
  unset VJ_Q4_KV_SPLIT VJ_Q4_CACHE_PACKED; [ $c = full ] || export VJ_Q4_CACHE_PACKED=1; [ $c = split ] && export VJ_Q4_KV_SPLIT=1
  gpuq run --exclusive --wait 7200 --max-sec 400 --stop-on-disconnect --purpose qwen4-twins-$c --desc "30 equal Qwen4 chats must have equal scores; names the card and layer of a rare wrong result ($c cache)" -- $O/vj_q4_swarm12 $G --max-seq 8192 --cache-gb 1 --secs 5 --sustain 60 --slots 30 --ctx $D/ctx2 --twins 90 --templog $D/log/tw_$c.temps --plan "1:0" > $D/log/tw_$c.log 2>&1
  echo "== $c rc $?"; grep -E 'TWINS|  card . layer|copies open|WATCHDOG' $D/log/tw_$c.log | cut -c1-260 | head -40; tail -n1 $D/log/tw_$c.log | cut -c1-250
done
