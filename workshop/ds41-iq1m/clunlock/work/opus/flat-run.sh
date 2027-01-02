#!/bin/bash
# flat-run.sh --cpu|NAME 16|1200 : newest combined selection against the same with one launch for all tokens
set -euo pipefail; P=/srv/dev/projects/ds41-iq1m; W=$P/clunlock/work; B=$W/b/flat; N=${1:?}; pos=${2:?}
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ! -s $B/diff ]]; (cd $B/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
o6=${VJ_M6_OPT:-0x64b5ffe}
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_SWEEP_OPTS=0x6497ffe,0x6497ffe VJ_IQ_SWEEP_OPTS_M6=$o6,$o6+livegrid+flat VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_REPS=21 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}"; cmd+=(--verify-sweep "${args[@]}"); python3 -I "$P/preflight.py" "${cmd[@]}"
[[ $N == --cpu ]] && exit 0
VJ_LANE=${VJ_LANE:-clunlock} "$P/card.sh" -c 0,1,2 -t 300 -p iq1-flat-launch -d "${VJ_DESC:-Six-word step on the real model: expert work of all six words in one launch against six launches, identical results required}" "$N" -- "${cmd[@]}"
