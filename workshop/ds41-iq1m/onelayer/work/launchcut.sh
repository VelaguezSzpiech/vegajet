#!/bin/bash
# launchcut.sh --cpu|NAME 16|1200|16,1200
# 6-arm alternating M=1 whole-step A/B on staging 9ddc48ad (mega15e base 0x5f597ffe) in ONE load (61 reps, exactness first):
#   Arm 0: 0x5f597ffe   -- staging 9ddc48ad M=1 baseline (downrows, no row1pairs)
#   Arm 1: 0x405f597ffe -- +obpub (bit 38: Rank 1/2 Attention OB fused P2P epoch publish, deletes 80 p2p_pub_m6)
#   Arm 2: 0x45f597ffe  -- +newwin (bit 34: 40-layer batched new_win D2H, deletes 39 copies)
#   Arm 3: 0x85f597ffe  -- +codepack (bit 35: contiguous VRAM code pack + 1-WG L2 prefetch tails)
#   Arm 4: 0x205f597ffe -- +descnc (bit 37: 40-layer MTYPE_NC VRAM routed desc + HDP MMIO flush, deletes 120 copies)
#   Arm 5: 0x6c5f597ffe -- +obpub+newwin+codepack+descnc ([launchcut] active=1)
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/o15
N=${1:?--cpu or run name}; pos=${2:?16 or 1200 or 16,1200}
[[ $pos == 16 || $pos == 1200 || $pos == 16,1200 ]]
(cd "$B/mod" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} ]]
m1=0x5f597ffe,0x405f597ffe,0x45f597ffe,0x85f597ffe,0x205f597ffe,0x6c5f597ffe
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=6 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_OPTS="$m1" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_EXACT=1
     VJ_IQ_SWEEP_REST_MS=80 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SWEEP_REPS=61 "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ $N == --cpu ]]; then exit 0; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=onelayer "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" -p onelayer-m1-launchcut "$N" -- "${cmd[@]}"
