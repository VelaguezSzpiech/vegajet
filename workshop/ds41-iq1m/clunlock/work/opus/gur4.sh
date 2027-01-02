#!/bin/bash
# gur4.sh 16|1200 : dry run and preflight of the engine at six rows: base without row kernels, all Down, + gate/up IQ1_S, + gate/up Q1_0. No card run from here
set -euo pipefail; P=/srv/dev/projects/ds41-iq1m; W=$P/clunlock/work; B=$W/b/gurows4; pos=${1:?}
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf); [[ ! -s $B/diff ]]; (cd $B/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
m1=0x5f597ffe,0x5f597ffe,0x5f597ffe,0x5f597ffe; m6=0x1f5b5ffe,0x5f5b5ffe,0x15f5b5ffe,0x35f5b5ffe
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=4 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_SWEEP_OPTS=$m1 VJ_IQ_SWEEP_OPTS_M1=$m1 VJ_IQ_SWEEP_OPTS_M6=$m6 VJ_IQ_SWEEP_M=6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_PAUSE_SEC=45 "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}"; python3 -I "$P/preflight.py" "${cmd[@]}" --verify-sweep "${args[@]}" && echo "preflight ok $pos"
