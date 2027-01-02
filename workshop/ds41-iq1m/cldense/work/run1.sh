#!/bin/bash
# run1.sh --cpu|NAME 16|1200   one row: mega12 selection (arm 0) against the same with r64 (arm 1), one load, 31.5 GiB limit because of the second copy (1.36 / 0.96 / 1.36 GB).
set -euo pipefail
cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/c1
N=${1:?}; pos=${2:?}; T=${3:-}; [[ $pos == 16 || $pos == 1200 ]]
[[ $(<"$B/commit") == $(<run1.commit) && ! -s $B/diff ]]
(cd mod/m14r && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
m1=0x1f597ffe,0x9f597ffe
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$PWD/mod/m14r" "$P/main/work/t26/in26/fit-code.in" "$pos")
extra=(VJ_IQ_SWEEP_REPS=41); gate=(-p dense-r64)
if [[ $pos == 16 ]]; then extra=(VJ_IQ_SWEEP_REPS=6); gate=(-m 'exact: one-row dense products on the 64-row copy at 16 tokens, no speed claim'); fi
if [[ $T == trace ]]; then mkdir -p traces; [[ ! -e traces/$N.tsv ]]; extra=(VJ_IQ_SWEEP_REPS=3 VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$PWD/traces/$N.tsv"); gate=(-m "trace: launch times of both arms, no speed claim"); fi
cmd=(taskset -c 9-11,21-23 env VJ_IQ_DENSE_R64=1 VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_OPTS="$m1" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 "${extra[@]}" "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}" 2>&1 | tail -3
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
[[ $N == --cpu ]] && exit 0
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_BATCH=0 VJ_LANE=cldense "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?}" "${gate[@]}" "$N" -- "${cmd[@]}"
