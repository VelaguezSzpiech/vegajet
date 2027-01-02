#!/bin/bash
# mega14r.sh: mega14 at 1,200 again with 61 repetitions (the program takes at most 61, more means 3): the first run had CPU load 25 and left one-row Down undecided (-189 [-379,+103] us)
# Conditions: whole program on CPUs 9-11,21-23 (other work of the machine keeps to 0-8,12-20). 41 repetitions per arm; at 16 only an exactness run.
# Exact precheck of every arm first, then the timed rounds. All arms are expected bit-equal to arm 0. Six rows were measured in mega13 and are unchanged.
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/r34
N=${1:?--cpu or run name}; pos=${2:?16 or 1200}; T=${3:-}
[[ $pos == 16 || $pos == 1200 ]]
[[ $(<"$B/commit") == 212ed79674c52184d6354ec972daf12efc7f76fe && ! -s $B/diff && $(realpath "$B/mod") == "$(realpath mod/m14)" ]]
(cd "$B/mod" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} ]]
m1=0x1f597ffe,0x5f597ffe,0xdf597ffe
m6=0x5f5b5ffe,0x5f5b5ffe,0x5f5b5ffe
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
extra=(VJ_IQ_SWEEP_REPS=61); gate=(-p iq1-down-row1,dense-row1-q8prep)
if [[ $pos == 16 ]]; then
  extra=(VJ_IQ_SWEEP_REPS=6); gate=(-m 'exact: one-row Down by output rows and the O_A+O_B pair at 16 tokens before the merge; no speed claim')
fi
if [[ $T == trace ]]; then
  mkdir -p traces; [[ ! -e traces/$N.tsv ]]
  extra=(VJ_IQ_SWEEP_REPS=3 VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$PWD/traces/$N.tsv")
  gate=(-m 'trace: attribute the measured mega14 selection, no speed claim')
fi
cmd=(taskset -c 9-11,21-23 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=3 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_OPTS="$m1" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_SWEEP_OPTS_M6="$m6" VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1
     VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 "${extra[@]}" "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ $N == --cpu ]]; then exit 0; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=clmega "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" "${gate[@]}" "$N" -- "${cmd[@]}"
