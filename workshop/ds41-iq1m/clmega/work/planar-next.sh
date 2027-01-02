#!/bin/bash
# S302 joint planar process. Physical layout is fixed, not a per-arm contrast.
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m
B=$PWD/b/${1:?build}; N=${2:?run or --cpu}
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} && ! -s $B/diff ]]
base=codevram+kavram
both=$base+engram+tap+rawsel+csanew+head1+headpar+unioncache+prep+collapse+beginfast+router1+routerrow
m1="$both,none,$base,$base+beginfast"
m6="$both+mix,none,$base,$base+beginfast+mix"
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" 16,1200)
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=4 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=1 VJ_IQ_PLANAR_Q1=1 VJ_IQ_SWEEP_OPTS="$m6" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_REPS=41 VJ_IQ_SWEEP_REST_MS=50 VJ_IQ_PAUSE_SEC=45 VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$PWD/tmp/$N" "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ $N == --cpu ]]; then exit 0; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=clmega "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" "$N" -- "${cmd[@]}"
