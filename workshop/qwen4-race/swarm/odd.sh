#!/bin/bash
# Which run writes the odd token? Reference: 1,000 tokens of 3 chats, one row per step, everything computed without snapshots or drafts.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G="--kdir $O/k6 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_HOST_THREADS=3
for c in split packed; do
  unset VJ_Q4_KV_SPLIT; [ $c = split ] && export VJ_Q4_KV_SPLIT=1
  gpuq run --exclusive --wait 7200 --max-sec 480 --stop-on-disconnect --purpose qwen4-odd-$c --desc "Which kind of run writes a different token: snapshots, drafts or several chats, against chats computed plainly ($c cache)" -- $O/vj_q4_swarm10 $G --max-seq 8192 --cache-gb 4 --secs 7 --sustain 60 --slots 30 --ctx $D/ctx2 --pincheck 1000 --templog $D/log/odd_$c.temps --plan "$ON 1:3 1:0 1:3 4:3 8:3 4:0 30:0 1:3 1:3" > $D/log/odd_$c.log 2>&1
  echo "== $c rc $?"; grep -E 'DIRECT|PREFILL|RESULT|differs|EXACT|copies open|copy card|WATCHDOG' $D/log/odd_$c.log | cut -c1-215; tail -n1 $D/log/odd_$c.log | cut -c1-250
done
