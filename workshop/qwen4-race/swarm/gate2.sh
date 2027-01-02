#!/bin/bash
# Quality of the lossy options during decode, 30 chats of 118K. Load 1: unchanged twice, split sums in the exchange, tail experts left out, both. Load 2: index scan every second step.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_HOST_THREADS=3 VJ_Q4_SHARED_ATTN=8 VJ_Q4_WIDE_SELECT=1 VJ_Q4_DENSE_ROWS=1 VJ_Q4_HC_ROWS=1 VJ_Q4_AR_PACKED=1 VJ_Q4_HEAD16=1
r() { n=$1; shift; env "$@" $D/../lanes/bin/gpuq run --exclusive --wait 7200 --max-sec 900 --stop-on-disconnect --purpose qwen4-gate-$n --desc "Does Qwen4 still find facts and continue code correctly with 30 chats of 118,000 tokens: $n" -- $O/vj_q4_gate2 --kdir $O/k7 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --text $D/ctx118/0.txt --tokens 117000 --templog $D/log/gate_$n.temps --modes "$MODES" $REF > $D/log/gate_$n.log 2>&1; echo "== $n rc $?"; grep -E '^GATE|  wrong' $D/log/gate_$n.log | cut -c1-330; }
MODES="- - VJ_Q4_AR_SPLIT=1 VJ_Q4_TOPK_TAIL=0.05 VJ_Q4_TOPK_TAIL=0.09" REF="--save $O/gate.ref" r exchange VJ_Q4_AR_SPLIT=0 VJ_Q4_TOPK_TAIL=0
[ -s $O/gate.ref ] && MODES="-" REF="--ref $O/gate.ref" r stride VJ_Q4_ATTN_CO=$O/k7/vj_q4_attn.co VJ_Q4_INDEX_STRIDE=2
