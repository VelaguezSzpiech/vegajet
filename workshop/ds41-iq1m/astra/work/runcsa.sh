#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/astra/work
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
while true; do
  a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ $a -ge 40 ]; then
    VJ_LANE=astra /srv/dev/projects/ds41-iq1m/card.sh -c 0,1,2 -t 300 csa257 -- env VJ_IQ_TILE=256 VJ_IQ_QUERY=1 VJ_IQ_SITES=1 VJ_IQ_PREFILL_POST=1 VJ_IQ_PREFILL_PAIR=1 VJ_IQ_PREFILL_LEAN=1 VJ_IQ_PREFILL_WIDE=1 VJ_IQ_PREFILL_OVERLAP=1 VJ_IQ_PREFILL_Q5X4=1 VJ_IQ_PREFILL_HC8=1 ./pre80/iq_prefill_decode --no-fallback --compare "$M" ../../iq1s/work/place/S302.place pre80/mod ../../main/work/t26/in26/fit-code.in 257 > cardcsa257.out 2>&1
    if [ -e cards/csa257.log ] && grep -qE 'MEASURED tile|peak memory' cards/csa257.log; then break; fi
    sleep 5
  fi
  sleep 2
done
