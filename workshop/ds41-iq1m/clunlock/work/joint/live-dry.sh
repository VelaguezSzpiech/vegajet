#!/bin/bash
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
B=${1:-$PWD/step/livegrid}
M=${2:-$P/clmega/work/mod/m6}
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$M" "$P/main/work/t26/in26/fit-code.in")
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_SWEEP_OPTS=0x6497ffe,0x6497ffe VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_REPS=20 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45)
for pair in '0x44b5ffe+livegrid,0x44b5ffe' 'none,0x44b5ffe+livegrid' 'none,none+livegrid'; do
 if "${cmd[@]}" VJ_IQ_SWEEP_OPTS_M6="$pair" "$B/iq" --no-fallback --dry "${args[@]}" 16; then exit 1;fi
done
cmd+=(VJ_IQ_SWEEP_OPTS_M6=0x44b5ffe,0x44b5ffe+livegrid "$B/iq" --no-fallback)
for pos in 16 1200;do
 "${cmd[@]}" --dry "${args[@]}" "$pos"
 python3 -I "$P/preflight.py" "${cmd[@]}" --verify-sweep "${args[@]}" "$pos"
done
