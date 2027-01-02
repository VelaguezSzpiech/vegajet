#!/bin/bash
# a1.sh --cpu|NAME 16|1200 [trace]   one load, four arms at one row: r64 base, +oaobchain, +qshare, +both. S302, the same experts in all arms.
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/${BLD:-c3}
N=${1:?--cpu or run name}; pos=${2:?16 or 1200}; T=${3:-}
[[ $pos == 16 || $pos == 1200 ]]
[[ ! -s $B/diff && $(<"$B/commit") == $(git -C ../src rev-parse HEAD) ]] || [[ $N == --cpu ]]
(cd "$B/mod" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} ]]
m1=0x1005f597ffe,0x41005f597ffe,0x81005f597ffe,0xc1005f597ffe
m6=0x5f5b5ffe,0x5f5b5ffe,0x5f5b5ffe,0x5f5b5ffe
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
extra=(VJ_IQ_SWEEP_REPS=61); gate=(-p attn-launch-ends)
if [[ $pos == 16 ]]; then extra=(VJ_IQ_SWEEP_REPS=6); gate=(-m 'exact: output products in one launch and shared q_b rows at 16 tokens; no speed claim'); fi
if [[ $T == trace ]]; then
  [[ ! -e traces/$N.tsv ]]; extra=(VJ_IQ_SWEEP_REPS=3 VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$PWD/traces/$N.tsv"); gate=(-m 'trace: attribute the measured attention launches, no speed claim')
fi
cmd=(taskset -c 9-11,21-23 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=4 VJ_IQ_DENSE_R64=1 VJ_IQ_QSHARE=${QS:-8192,0} VJ_IQ_CARD_LIMIT_GIB=${LIM:-31.37} VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_OPTS="$m1" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_SWEEP_OPTS_M6="$m6" VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1
     VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 "${extra[@]}" "$B/iq" --no-fallback)
VJ_ALLOW_GPU=0 "${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ $N == --cpu ]]; then exit 0; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=clrace1 "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" "${gate[@]}" "$N" -- "${cmd[@]}"
