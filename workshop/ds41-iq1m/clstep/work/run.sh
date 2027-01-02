#!/bin/bash
# run.sh BUILD NAME POS M_LIST REPS [ENV=..]...   whole step on three cards from clstep/work/b/BUILD; prints speeds
P=/srv/dev/projects/ds41-iq1m; W=$P/clstep/work; B=$1 N=$2 POS=$3 M=$4 R=$5; shift 5; X=; [ $POS -gt 448 ] && X=VJ_IQ_PAUSE_SEC=45
for t in 1 2 3 4; do
 until [ $(awk '/MemAvailable/{print int($2/104857.6)}' /proc/meminfo) -ge 405 ]; do sleep .4; done
 rm -f $W/cards/$N.log
 VJ_LANE=clstep $P/card.sh -c 0,1,2 -t 300 $N -- env VJ_IQ_VERIFY_FLOW=1 VJ_IQ_SWEEP_M=$M VJ_IQ_SWEEP_REPS=$R $X "$@" $W/b/$B/iq --no-fallback --verify-sweep /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf ${PLACE:-$P/iq1s/work/place/S302.place} $W/b/$B/mod $P/main/work/t26/in26/fit-code.in $POS 2>&1 | tail -1 | cut -c1-300
 grep -qa 'MEASURED\|vegajet::kfd' $W/cards/$N.log && break
 grep -qa 'heartbeat\|not drained' $W/cards/$N.log || break; sleep 15
done
grep -aE 'SPREAD|med_step|TIMELINE|EXACT|FAIL|NO-FALLBACK|refused|comparison|fail_drain' $W/cards/$N.log | cut -c1-330
