#!/bin/bash
# The packed exchange has its own memory: every score of every step checked, 16 runs. Then the shared memory again as a control, 5 runs.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_HOST_THREADS=3
for c in full split; do
  [ $c = split ] && export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1
  gpuq run --exclusive --wait 7200 --max-sec 540 --stop-on-disconnect --purpose qwen4-fixed-$c --desc "Fix of the rare wrong tokens: packed exchange with its own memory, every score checked, then the old version as control ($c cache)" -- $O/vj_q4_swarm15 --kdir $O/k6 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --max-seq 8192 --cache-gb 2 --secs 6 --sustain 60 --slots 30 --ctx $D/ctx2 --pincheck 600 --audit 1 --templog $D/log/fx_$c.temps --plan "$ON 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3 4:3 6:3 8:3 16:0 30:0 env:VJ_Q4_AR_SHARED_CELLS=1 4:3 4:3 4:3 4:3 4:3" > $D/log/fx_$c.log 2>&1
  echo "== $c rc $?"; grep -E 'SHARED_CELLS|AUDIT (so|hist)|^ +now:|EXACT|copies open' $D/log/fx_$c.log | cut -c1-190; tail -n1 $D/log/fx_$c.log | cut -c1-200
done
