#!/bin/bash
# ends1.sh --cpu|NAME 16|1200 [trace]   one load, one row, four arms: base; dnpub+waitcopy+listwait; dnpub; waitcopy+listwait
set -euo pipefail
cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/${BUILD:-r3}; N=${1:?--cpu or run name}; pos=${2:?16 or 1200}; T=${3:-}
[[ $pos == 16 || $pos == 1200 ]]; [[ ! -s $B/diff ]] || { echo "build has uncommitted changes"; exit 1; }
(cd "$B/mod/" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
m1=0x5f597ffe,0xe00005f597ffe,0x200005f597ffe,0xc00005f597ffe
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
extra=(VJ_IQ_SWEEP_REPS=61); gate=(-p ffn-data-launches)
[[ $pos == 16 ]] && { extra=(VJ_IQ_SWEEP_REPS=6); gate=(-m 'exact: one-row feed-forward launches that only move data folded into their neighbours, 16 tokens, no speed claim'); }
if [[ $T == trace ]]; then mkdir -p traces; [[ ! -e traces/$N.tsv ]]; extra=(VJ_IQ_SWEEP_REPS=3 VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$PWD/traces/$N.tsv"); gate=(-m 'trace: attribute the one-row feed-forward half, no speed claim'); fi
cmd=(taskset -c 9-11,21-23 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=4 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_OPTS="$m1" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1
     VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 "${extra[@]}" "$B/iq" --no-fallback)
VJ_ALLOW_GPU=0 "${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
[[ $N == --cpu ]] && exit 0
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=clrace5 "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" "${gate[@]}" "$N" -- "${cmd[@]}"
