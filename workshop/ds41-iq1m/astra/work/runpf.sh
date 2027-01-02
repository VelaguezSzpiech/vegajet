#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/astra/work
while true; do
  a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ $a -ge 40 ]; then
    VJ_LANE=astra /srv/dev/projects/ds41-iq1m/card.sh -c 0,1,2 -t 300 pf1200a -- env VJ_IQ_VERIFY_FLOW=1 VJ_IQ_PAUSE_SEC=45 VJ_IQ_FLOW_REF=1 ./pre80/iq_prefill_decode --no-fallback --prefill-flow /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf ../../iq1s/work/place/S302.place pre80/mod ../../main/work/t26/in26/fit-code.in 1200 > cardpf1200a.out 2>&1
    if [ -e cards/pf1200a.log ] && grep -qE 'MEASURED prefill-flow|peak memory' cards/pf1200a.log; then break; fi
    sleep 5
  fi
  sleep 2
done
