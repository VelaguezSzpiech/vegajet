#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/astra/work
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
while true; do
  a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ $a -ge 40 ]; then
    VJ_LANE=astra /srv/dev/projects/ds41-iq1m/card.sh -c 0,1,2 -t 300 qualprose -- env VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_VERIFY_FLOW=1 VJ_IQ_FLOW_SURVEY=1 VJ_IQ_FLOW_SURVEY_NAMES=fit-prose,test-prose VJ_IQ_FLOW_TOP1=1 VJ_IQ_PAUSE_SEC=20 VJ_IQ_FLOW_PAUSE_STEP=1024 ./pre83/iq_prefill_decode --no-fallback --prefill-flow "$M" ../../iq1s/work/place/S315.place pre80/mod /srv/dev/projects/ds41-iq1m/clprefill/work/in 8192 > cardqualprose.out 2>&1
    if [ -e cards/qualprose.log ] && grep -qE 'MEASURED prefill-flow-survey|peak memory' cards/qualprose.log; then break; fi
    sleep 5
  fi
  sleep 2
done
