#!/bin/bash
# run4.sh BUILD NAME POS [ENV=..]...  all switches on against all off in one load, 41 alternating rounds, exact check
P=/srv/dev/projects/ds41-iq1m; W=$P/clmega/work; B=$W/b/$1; N=$2 POS=$3; shift 3; O=$(python3 $W/pair.py); A=$(tr ',;' '\n\n' <<<"$O" | wc -l)
[ $POS = 16 ] && X="VJ_IQ_SWEEP_REPS=41 VJ_IQ_SWEEP_REST_MS=80" || X="VJ_IQ_SWEEP_REPS=41 VJ_IQ_SWEEP_REST_MS=50 VJ_IQ_PAUSE_SEC=45"
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ]; do sleep 5; done
VJ_LANE=clmega $P/card.sh -d "All step fixes switched on together against all off in one load: whole-step time and exact check at position $POS" -c 0,1,2 -t 300 $N -- env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=$A VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=1 VJ_IQ_SWEEP_OPTS="$O" VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 $X "$@" $B/iq --no-fallback --verify-sweep /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf $P/iq1s/work/place/S302.place $B/mod $P/main/work/t26/in26/fit-code.in $POS > $W/tmp/$N.card.txt 2>&1; [ -e $W/cards/$N.log ] || { echo "NOT QUEUED:"; tail -3 $W/tmp/$N.card.txt; exit 1; }
python3 $W/pair.py $W/cards/$N.log > $W/cards/$N.eval; grep -aE 'EXACT|FAIL|NO-FALLBACK|REFUSED|refused|parity' $W/cards/$N.log | cut -c1-220; cat $W/cards/$N.eval; tail -1 $W/cards/$N.log | cut -c1-200
