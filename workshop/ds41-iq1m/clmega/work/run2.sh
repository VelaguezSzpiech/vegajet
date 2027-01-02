#!/bin/bash
# run.sh BUILD NAME [ENV=..]...  the combined sweep: one load, all arms, one and six rows, positions 16 and 1200
P=/srv/dev/projects/ds41-iq1m; W=$P/clmega/work; B=$W/b/$1; N=$2; shift 2; O=$(python3 $W/arms2.py); A=$(tr ',' '\n' <<<"$O" | wc -l)
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ]; do sleep 5; done
VJ_LANE=clmega $P/card.sh -c 0,1,2 -t 300 $N -- env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=$A VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=1 VJ_IQ_SWEEP_OPTS="$O" VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=9 VJ_IQ_SWEEP_WARM=1 VJ_IQ_SWEEP_REST_MS=80 VJ_IQ_PAUSE_SEC=45 VJ_IQ_EXACT=1 "$@" $B/iq --no-fallback --verify-sweep /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf $P/iq1s/work/place/S302.place $B/mod $P/main/work/t26/in26/fit-code.in ${POS:-16,1200} >/dev/null 2>&1
python3 $W/arms2.py $W/cards/$N.log > $W/cards/$N.eval; grep -aE 'EXACT|FAIL|NO-FALLBACK|REFUSED|refused|parity' $W/cards/$N.log | cut -c1-220; cat $W/cards/$N.eval; tail -1 $W/cards/$N.log | cut -c1-200
