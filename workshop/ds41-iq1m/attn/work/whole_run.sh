#!/bin/bash
# whole_run.sh BIN_DIR NAME POS [ENV=..]...
P=/srv/dev/projects/ds41-iq1m; B=$1 N=$2 POS=$3; shift 3
for try in 1 2 3 4; do
  until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ]; do sleep 5; done
  VJ_LANE=attn $P/card.sh -c 0,1,2 -t 300 $N -- env VJ_IQ_VERIFY_FLOW=1 "$@" $B/iq --no-fallback --verify-sweep /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf ${PLACE:-$P/iq1s/work/place/S302.place} $B/mod $P/main/work/t26/in26/fit-code.in $POS 2>&1 | tail -1
  grep -qa 'MEASURED\|vegajet::kfd' $P/attn/work/cards/$N.log && break
  tail -1 $P/attn/work/cards/$N.log | grep -q 'heartbeat\|not drained' || break
  sleep 20
done
grep -aE 'med_step|SPREAD|G2 parity|EXACT|FAIL|NO-FALLBACK|refused|chain' $P/attn/work/cards/$N.log | cut -c1-215
