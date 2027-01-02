#!/bin/bash
# run3.sh BUILD NAME POS [ENV=..]...  the combined sweep: one load, all arms, one and six rows, position 16 or 1200
set -eu -o pipefail
P=/srv/dev/projects/ds41-iq1m; W=$P/clmega/work; B=$W/b/$1; N=$2 POS=$3; shift 3; O=$(python3 $W/arms3.py $POS); A=$(tr ',;' '\n\n' <<<"$O" | wc -l)
X="VJ_IQ_SWEEP_REPS=41 VJ_IQ_SWEEP_REST_MS=50 VJ_IQ_PAUSE_SEC=45"
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ]; do sleep 5; done
VJ_LANE=clmega $P/card.sh -d "${VJ_DESC:?describe the specific comparison before queueing}" -c 0,1,2 -t 300 $N -- env VJ_IQ_PLANAR=1 VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=$A VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=1 VJ_IQ_SWEEP_OPTS="$O" VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 $X "$@" $B/iq --no-fallback --verify-sweep /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf $P/iq1s/work/place/S302.place $B/mod $P/main/work/t26/in26/fit-code.in $POS
python3 "$W/arms3.py" "$POS" "$W/cards/$N.log" | tee "$W/cards/$N.eval"
