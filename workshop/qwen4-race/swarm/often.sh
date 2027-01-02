#!/bin/bash
# How often does a run with drafts write an odd token? 10 x 4 chats with 3 drafts against plainly computed text, for the three caches.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G="--kdir $O/k6 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_HOST_THREADS=3
for c in split packed full; do
  unset VJ_Q4_KV_SPLIT VJ_Q4_CACHE_PACKED; [ $c = full ] || export VJ_Q4_CACHE_PACKED=1; [ $c = split ] && export VJ_Q4_KV_SPLIT=1
  gpuq run --exclusive --wait 7200 --max-sec 480 --stop-on-disconnect --purpose qwen4-often-$c --desc "How often does a run with drafts write an odd token: about 38,000 tokens against plainly computed text ($c cache)" -- $O/vj_q4_swarm11 $G --max-seq 8192 --cache-gb 2 --secs 7 --sustain 60 --slots 30 --ctx $D/ctx2 --pincheck 1000 --templog $D/log/often_$c.temps --plan "$ON 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3" > $D/log/often_$c.log 2>&1
  echo "== $c rc $?"; grep -E 'DIRECT|differs|EXACT|copies open|WATCHDOG' $D/log/often_$c.log | cut -c1-150; grep -c RESULT $D/log/often_$c.log; tail -n1 $D/log/often_$c.log | cut -c1-250
done
