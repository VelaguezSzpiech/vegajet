#!/bin/bash
# spec.sh NAME N [ENV=..]...  joined draft loop on the real model, N answer tokens per prompt. PLACE, BIN, MOD, T can be set.
P=/srv/dev/projects/ds41-iq1m; W=$P/cldraft/work; n=$1 N=$2; shift 2
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ]; do sleep 1; done
VJ_LANE=cldraft TAIL=5 $P/card.sh -d "${VJ_DESC:-$DESC}" -c 0,1,2 -t ${T:-240} $n -- env VJ_IQ_VERIFY_FLOW=1 "$@" ${BIN:-$W/iq} --no-fallback --spec /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf ${PLACE:-$P/iq1s/work/place/S302.place} ${MOD:-$P/main/work/step/ov_26c75802/mod} ${PROMPTS:-$P/draft/prompts.txt} $N
grep -aE 'SPEC|FAIL|NO-FALLBACK|refused|comparison|peak' $W/cards/$n.log | cut -c1-420
