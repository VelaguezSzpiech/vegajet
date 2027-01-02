#!/bin/bash
# far.sh --cpu|NAME BUILD "FAR LIST" [REPS] : one load, real prompt of 1,200 tokens, then the same text at far positions (KV filled with repeated real rows).
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/$2; N=$1
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ! -s $B/diff ]] || { echo "build from committed source first"; exit 2; }
m1=${M1:-0x5f597ffe}; m6=${M6:-0x5f5b5ffe}
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$(realpath $B/mod)" "$P/main/work/t26/in26/${TEXT:-fit-code}.in" 1200)
cmd=(taskset -c 0-8,12-20 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=${ARMS:-2} VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
  VJ_IQ_SWEEP_OPTS="${m1}" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_SWEEP_OPTS_M6="$m6" VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45
  VJ_IQ_FAR="$3" VJ_IQ_SWEEP_REPS=${4:-11} VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$PWD/traces/$N" ${EXTRA:-} "$B/iq" --no-fallback)
VJ_ALLOW_GPU=0 "${cmd[@]}" --dry "${args[@]}" 2>&1 | tail -4
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"; [[ $N != --cpu ]] || exit 0
# PROOF=slug[,slug]: speed test under these proofs (card.sh -p), else a run without a speed claim
unset VJ_KIND VJ_PROOF; how=(-m "${VJ_WHY:-trace: where the step spends its time at 64K, 256K and 1M positions, no speed claim}"); [[ -z ${PROOF:-} ]] || how=(-p "$PROOF")
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=${LANE:-clctx} "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?}" "${how[@]}" "$N" -- "${cmd[@]}"
