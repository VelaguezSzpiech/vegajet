#!/bin/bash
# Combined window-fix confirmation. Same file layout as mega4 for cold/replay diagnostics.
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m
B=$PWD/b/r16
pos=${2:?position required}
[[ $pos == 16 || $pos == 1200 ]]
# CSA owner withdrew idxfast pending a fresh CPU/card check. Do not select it.
O=$(python3 pair.py)
O="${O/+idxfast/},codevram,none" # combined, none, codevram, none
IFS=, read -ra arms <<< "$O"
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} && ! -s $B/diff ]]
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in")
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=${#arms[@]} VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_SWEEP_OPTS="$O" VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_REPS=41 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}" "$pos"
cmd+=(--verify-sweep "${args[@]}" "$pos")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ ${1:-} == --cpu ]]; then exit 0; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=clmega "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" "$1" -- "${cmd[@]}"
