#!/bin/bash
# Is the split exchange really slower together with the new exact switches, or was the processor busy? Three alternating pairs, 2,500 tokens (the exchange does not depend on the length), load of the processor logged.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
gpuq verify || exit 9
(while :; do echo "$(date +%s.%N | cut -c1-14) $(cut -d' ' -f1,4 /proc/loadavg)"; sleep 1; done > $D/log/split2.load) & L=$!; trap 'kill $L' EXIT
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=3 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_AR_SPLIT=0 VJ_Q4_AR_STRIPE=0 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO=$O/k7/vj_q4_attn.co
A="30:0 16:0"; X="env:VJ_Q4_AR_SPLIT=1 $A env:VJ_Q4_AR_STRIPE=1 $A env:VJ_Q4_AR_STRIPE= env:VJ_Q4_AR_SPLIT= $A"
$O/vj_q4_swarm28 --kdir $O/k7 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --max-seq 8192 --ctx $D/ctx2 --cache-gb 1 --secs 4 --sustain 60 --slots 30 --templog $D/log/split2.temps --plan "$ON $A $X $X"
