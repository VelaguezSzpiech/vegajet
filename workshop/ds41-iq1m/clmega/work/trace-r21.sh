#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/r21
N=${1:?--cpu or new trace name}
[[ $N == --cpu || $N =~ ^[a-zA-Z0-9_.-]+$ ]]
[[ $(<"$B/commit") == "$(git -C ../src rev-parse f174b892)" && ! -s $B/diff ]]
[[ $(realpath "$B/mod") == "$(realpath mod/m7)" ]]
python3 ../src/proofs/combined-code-vram/check.py "$B/mod"
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} ]]
mkdir -p traces
for p in 16 1200; do [[ ! -e traces/$N.p$p.tsv ]]; done
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" 16,1200)
# Arm zero is the measured mega6 selection. Keep the unmodified control for the cold precheck.
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=3 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_OPTS=0x44b5ffe,none VJ_IQ_SWEEP_OPTS_M1=0x6497ffe,none VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1
     VJ_IQ_SWEEP_REPS=4 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$PWD/traces/$N" "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ $N == --cpu ]]; then exit 0; fi
VJ_LANE=clmega "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" -m 'trace: attribute the measured mega6 selection at both positions, no speed claim' "$N" -- "${cmd[@]}"
