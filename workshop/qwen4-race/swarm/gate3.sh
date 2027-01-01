#!/bin/bash
# gate3.sh NAME "MODES" [--ref FILE | --save FILE]: 118K quality check of lossy switches on top of tonight's exact switches, one load. "-" = unchanged.
# STRICT=1 (use it, the old check alone misses damage): next token on text outside the context (quality/fresh.txt) and 30 free tasks run against tests.
# Floor of the owner: next token at most 0.3 points below "-", no fewer tasks solved. The first mode must be "-".
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit; K=${KDIR:-$O/k10}
eval "$(grep '^export VJ_Q4_CACHE_PACKED' $D/ablit1_run.sh | sed "s#\$O/k7#$K#g")"; eval "$(grep -E '^ON=' $D/ablit1_run.sh)"
for s in ${ON//env:/} VJ_Q4_ROW_OWNER=9 VJ_Q4_MAX_ROWS=64 VJ_Q4_MOE_WIDE=1 VJ_Q4_GDN_CHECK=2 VJ_Q4_GDN_CHECK_CO=$K/vj_q4_gdn_check.co VJ_Q4_TOPK_TAIL=0 $START; do export "${s?}"; done
n=$1 modes=$2; shift 2
[ "$STRICT" ] && set -- "$@" --means-text $D/quality/fresh.txt --tasks $D/quality/tasks.txt --tasks-out $D/log/tasks_$n.jsonl && rm -f $D/log/tasks_$n.jsonl
$D/../lanes/bin/gpuq run --exclusive --wait 7200 --max-sec ${SEC:-900} --stop-on-disconnect --purpose qwen4-gate-$n --desc "Does Qwen4 still find facts and continue code correctly with 30 chats of 118,000 tokens: $n" -- ${PROG:-$O/vj_q4_gate_final} --kdir $K --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --text $D/ctx118/0.txt --tokens 117000 --templog $D/log/gate_$n.temps --modes "$modes" "$@" > $D/log/gate_$n.log 2>&1
rc=$?; grep -E '^GATE|error|cannot|timed' $D/log/gate_$n.log | cut -c1-330; echo "rc $rc"
[ "$STRICT" ] && python3 $D/quality/tasks.py score $D/log/tasks_$n.jsonl
