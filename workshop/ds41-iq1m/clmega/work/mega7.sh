#!/bin/bash
# mega7.sh --cpu|NAME 16|1200 [trace]   mega6 against mega6 + six-row mix pair, + attention metadata in card memory, + live routed grids.
# Exact precheck of every arm first, then 20 timed rounds. All increments are expected bit-equal to arm 0 at six rows.
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/r25
N=${1:?--cpu or run name}; pos=${2:?16 or 1200}; T=${3:-}
[[ $pos == 16 || $pos == 1200 ]]
[[ $(<"$B/commit") == 91f43e7c14fd34bcf7dff4f99a342a03d33b5266 && ! -s $B/diff && $(realpath "$B/mod") == "$(realpath mod/m8)" ]]
(cd "$B/mod" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} ]]
m1=0x6497ffe,0x16497ffe,0x6497ffe,none
m6=0x44b5ffe,0x64b5ffe,0x164b5ffe,0x164b5ffe+livegrid
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
extra=(VJ_IQ_SWEEP_REPS=21); gate=(-p dense-m6-mixpair)
if [[ $T == trace ]]; then
  mkdir -p traces; [[ ! -e traces/$N.tsv ]]
  extra=(VJ_IQ_SWEEP_REPS=4 VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$PWD/traces/$N.tsv")
  gate=(-m 'trace: attribute the measured mega7 selection, no speed claim')
fi
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=4 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_OPTS="$m1" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_SWEEP_OPTS_M6="$m6" VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1
     VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 "${extra[@]}" "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ $N == --cpu ]]; then exit 0; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=clmega "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" "${gate[@]}" "$N" -- "${cmd[@]}"
