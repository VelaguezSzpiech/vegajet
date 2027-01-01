#!/bin/bash
# Program or machine? The program of 20:18 (0 odd runs in 504,000 tokens until then) and the current one, full cache, same plan, one after the other.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_HOST_THREADS=3
for c in "old vj_q4_swarm5 k5" "new vj_q4_swarm11 k6"; do set -- $c
  gpuq run --exclusive --wait 7200 --max-sec 420 --stop-on-disconnect --purpose qwen4-when-$1 --desc "Rare odd tokens since 20:38: does the $1 program write them under the same conditions" -- $O/$2 --kdir $O/$3 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --max-seq 8192 --cache-gb 2 --secs 7 --sustain 60 --slots 30 --ctx $D/ctx2 --templog $D/log/when_$1.temps --plan "$ON 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3" > $D/log/when_$1.log 2>&1
  echo "== $1 rc $?"; grep -E 'differs|EXACT|copies open' $D/log/when_$1.log | cut -c1-150; tail -n1 $D/log/when_$1.log | cut -c1-250
done
