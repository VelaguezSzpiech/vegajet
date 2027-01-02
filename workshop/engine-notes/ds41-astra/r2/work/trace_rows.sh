#!/bin/bash
# Immutable r3 baseline; diagnostic target timelines, no speedup claim.
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m
B=$PWD/b/trace-r3
N=${1:---cpu}
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
test ! -s "$B/diff"
"$B/gate" "$B"/mod/*.hsaco > "$PWD/trace-module-gate.log" 2>&1 || true
if rg 'FATAL' "$PWD/trace-module-gate.log" | rg -v 'not listed'; then exit 1; fi
A=$((1<<49|1<<45|7<<56|1<<53))
M=$(printf '0x%x' $((0x5f5b5ffe|A)))
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" 1200)
cmd=(taskset -c 0-4 env OMP_NUM_THREADS=4 VJ_IQ_LOAD_THREADS=4
 VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_CODE_BOTH=1
 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
 VJ_IQ_SWEEP_OPTS="$M,$M" VJ_IQ_SWEEP_M=2,3,4,5 VJ_IQ_SWEEP_WARM=1
 VJ_IQ_EXACT=0 VJ_IQ_SWEEP_SINGLE=0 VJ_IQ_PICKS=1 VJ_IQ_WALK=0
 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45
 VJ_IQ_FAR=1047920 VJ_IQ_SWEEP_REPS=3 VJ_STEP_TIMELINE=1
 VJ_STEP_TIMELINE_FILE="$PWD/traces/$N" "$B/iq" --no-fallback)
VJ_ALLOW_GPU=0 "${cmd[@]}" --dry "${args[@]}" > "$PWD/trace-dry.log" 2>&1
tail -n 4 "$PWD/trace-dry.log"
python3 -I "$P/preflight.py" "${cmd[@]}" --verify-sweep "${args[@]}"
[[ $N != --cpu ]] || exit 0
awk '/MemAvailable/{exit !($2 >= 42*1048576)}' /proc/meminfo || { echo 'Need 42 GiB available RAM'; exit 3; }
export VJ_BATCH=0 VJ_LANE=astra2
exec "$P/card.sh" -c 0,1,2 -t 300 -d "Record target-model launch timelines for two to five draft rows at one million context to locate remaining bottlenecks" -m "trace: missing target timelines for rows two through five at one million context, committed attention r3 baseline" "$N" -- "${cmd[@]}" --verify-sweep "${args[@]}"
