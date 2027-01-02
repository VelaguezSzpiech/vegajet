#!/bin/bash
set -eu
cd /srv/dev/projects/ds41-iq1m/clstate/work
R=/srv/dev/projects/ds41-iq1m
export VJ_LANE=clstate VJ_IQ_VERIFY_FLOW=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=15 VJ_IQ_PAUSE_SEC=45 VJ_FLOW_ARMS=8 VJ_IQ_SWEEP_REST_MS=50
export VJ_IQ_SWEEP_OPTS=none,nofence,mix,posty,prep,routerx,mix+posty+prep+routerx,nofence+mix+posty+prep+routerx+idxpar
args=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf "$R/iq1s/work/place/S302.place" "$PWD/b/w3/mod" "$R/main/work/t26/in26/fit-code.in")
cmd=("$PWD/b/w3/iq" --no-fallback --verify-sweep "${args[@]}" 16,1200)
python3 "$R/preflight.py" "${cmd[@]}"
VJ_PROOF=state-screen python3 "$R/card_gate.py" clstate
if [[ ${1:-} == dry ]]; then
  for n in 16 1200; do "$PWD/b/w3/iq" --no-fallback --dry "${args[@]}" "$n"; done
elif [[ ${1:-} == run ]]; then
  exec "$R/card.sh" -p state-screen -d "${VJ_DESC:?}" -c 0,1,2 -t 300 s16_1200c -- "${cmd[@]}"
else exit 2; fi
