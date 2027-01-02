#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/astra/work
while true; do
  a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ $a -ge 40 ]; then
    VJ_LANE=astra /srv/dev/projects/ds41-iq1m/card.sh -c 0,1,2 -t 300 pre76all4 -- env VJ_IQ_QUERY=1 VJ_IQ_SITES=1 VJ_IQ_PREFILL_POST=1 VJ_IQ_PREFILL_PAIR=1 VJ_IQ_PREFILL_LEAN=1 VJ_IQ_PREFILL_WIDE=1 VJ_IQ_PREFILL_OVERLAP=1 VJ_IQ_PREFILL_Q5X4=1 VJ_IQ_PREFILL_HC8=1 ./pre76/iq_prefill_decode --no-fallback --compare "/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf" ../../iq1s/work/place/S302.place pre76/mod ../../main/work/t26/in26/fit-code.in 129 2>&1 | tail -n 130 > card76.out
    if [ -e cards/pre76all4.log ] && grep -qE 'MEASURED|peak memory' cards/pre76all4.log; then break; fi
    sleep 5
  fi
  sleep 2
done
