#!/bin/bash
# wave.sh NAME "what this decides" "PLAN" [bench arguments]: one 118K load with every ablit1 switch, then PLAN. START="NAME=VALUE ..." adds startup switches,
# PROG and KDIR choose program and kernels, SEC the limit. $DR in PLAN stands for the draft switches of ablit1. Log: swarm/log/NAME.log
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
[ $# -ge 3 ] || { sed -n 2,3p "$0"; exit 2; }
K=${KDIR:-$O/k9}; P=${PROG:-$O/vj_q4_swarm_rows}
eval "$(grep '^export VJ_Q4_CACHE_PACKED' $D/ablit1_run.sh | sed "s#\$O/k7#$K#g")"; eval "$(grep -E '^(ON|DR)=' $D/ablit1_run.sh)"
for s in $START; do export "${s?}"; done
name=$1 why=$2 plan=${3//\$DR/$DR}; shift 3
/srv/dev/projects/qwen4-race/lanes/bin/gpuq run --exclusive --wait 7200 --max-sec ${SEC:-600} --stop-on-disconnect --purpose qwen4-$name --desc "$why" -- $P --kdir $K --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --max-seq 122880 --cache-gb 1 --secs ${SECS:-4} --sustain 60 --slots 30 --ctx $D/ctx118 --pin 1 --templog $D/log/$name.temps --park /srv/ai/work/qwen4-park --park-gb 8 --plan "$ON $plan" "$@" > $D/log/$name.log 2>&1
rc=$?; grep -E '^(RESULT|SWITCH VJ_Q4_ROW|EXACT|row owners)|error|FAIL|timed out|die' $D/log/$name.log | cut -c1-330; echo "rc $rc"; exit $rc
