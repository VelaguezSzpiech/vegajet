#!/bin/bash
# Quality of the lossy options during decode, 30 chats of 118K: unchanged, index reuse every second step, 8-bit exchange. One load each.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=3 VJ_Q4_SHARED_ATTN=8 VJ_Q4_WIDE_SELECT=1 VJ_Q4_DENSE_ROWS=1 VJ_Q4_HC_ROWS=1 VJ_Q4_AR_PACKED=1 VJ_Q4_HEAD16=1
r() { n=$1; p=$2; shift 2; env "$@" $D/../lanes/bin/gpuq run --exclusive --wait 7200 --max-sec 900 --stop-on-disconnect --purpose qwen4-gate-$n --desc "Does Qwen4 still find facts and continue code correctly with 30 chats of 118,000 tokens: $n" -- $p --kdir $O/k8 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --text $D/ctx118/0.txt --tokens 117000 --templog $D/log/gate_$n.temps --modes "$MODES" $REF > $D/log/gate_$n.log 2>&1; echo "== $n rc $?"; grep -E '^GATE|  wrong' $D/log/gate_$n.log | cut -c1-330; }
MODES="- -" REF="--save $O/gate.ref" r plain $O/vj_q4_gate_attn X=1 || exit 1
MODES="-" REF="--ref $O/gate.ref" r stride $O/vj_q4_gate_attn VJ_Q4_ATTN_CO=$O/k8/vj_q4_attn.co VJ_Q4_INDEX_STRIDE=2
MODES="-" REF="--ref $O/gate.ref" r int8 $O/vj_q4_gate VJ_Q4_SCAN_SPLIT=47 VJ_Q4_AR_INT8=1
