#!/bin/bash
# intertok.sh --cpu|NAME 16|1200|16,1200
# 2-arm alternating 32-consecutive-token raw M=1 A/B on staging 9ddc48ad (mega15e base 0x5f597ffe):
#   Arm 0: 0x5f597ffe   -- staging 9ddc48ad baseline (120 kfd_memcpy_u32 + separate 3-card sync/token)
#   Arm 1: 0x805f597ffe -- +intertok bit 39 (1-launch 40-WG commit_ring_m6 folded into lm_head)
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/o15
N=${1:?--cpu or run name}; pos=${2:?16 or 1200 or 16,1200}
[[ $pos == 16 || $pos == 1200 || $pos == 16,1200 ]]
(cd "$B/mod" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} ]]
m1=0x5f597ffe,0x805f597ffe
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_OPTS="$m1" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_DECODE_STEPS=32 VJ_IQ_EXACT=1
     VJ_IQ_SWEEP_REST_MS=100 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SWEEP_REPS=17 "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}"
cmd+=(--decode-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ $N == --cpu ]]; then exit 0; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=onelayer "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" -p onelayer-intertok-pause "$N" -- "${cmd[@]}"
