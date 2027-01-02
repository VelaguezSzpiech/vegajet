#!/bin/bash
P=/srv/dev/projects/ds41-iq1m; W=$P/experts/work/s34; N=$1; POS=$2; shift 2
for try in 1 2 3 4; do
  until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ]; do sleep 10; done
  VJ_LANE=experts $P/card.sh -c 0,1,2 -t 300 $N -- env VJ_IQ_VERIFY_FLOW=1 "$@" $W/iq --no-fallback --verify-sweep /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf ${PLACE:-$P/iq1s/work/place/S302.place} $W/mod $P/main/work/t26/in26/fit-code.in $POS > $W/$N.out 2>&1
  rc=$?
  tail -n 150 $W/$N.out
  grep -qa 'MEASURED\|vegajet::kfd' $W/$N.out && break
  tail -1 $W/$N.out | grep -q 'heartbeat\|not drained' || break
  sleep 20
done
grep -aE 'med_step|SPREAD|EXACT|FAIL|NO-FALLBACK|refused|PATH m=' $W/$N.out | cut -c1-230 | tail -n 80
