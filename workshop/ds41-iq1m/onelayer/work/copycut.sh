#!/bin/bash
# copycut.sh --cpu|NAME 16|1200|16,1200
# 4-arm alternating M=1 whole-step A/B on staging b7affe7f (mega14) in ONE load:
#   Arm 0: 0xdf597ffe   -- staging b7affe7f baseline (downrows bit 30 + row1pairs bit 31)
#   Arm 1: 0x10df597ffe -- +peerx (bit 36: non-coherent L2-cached P2P x on ranks 1/2, deletes 80 kfd_memcpy_u32)
#   Arm 2: 0x20df597ffe -- +descnc (bit 37: non-coherent 40-layer VRAM routed descriptors + HDP MMIO flush, deletes 120 kfd_memcpy_u32)
#   Arm 3: 0x30df597ffe -- +peerx+descnc (full copycut, [copycut] active=1)
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/ds41-iq1m; B=$PWD/b/o14
N=${1:?--cpu or run name}; pos=${2:?16 or 1200 or 16,1200}
[[ $pos == 16 || $pos == 1200 || $pos == 16,1200 ]]
(cd "$B/mod" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ${#G[@]} == 1 && -s ${G[0]} ]]
m1=0xdf597ffe,0x10df597ffe,0x20df597ffe,0x30df597ffe
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
cmd=(env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=4 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
     VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_OPTS="$m1" VJ_IQ_SWEEP_OPTS_M1="$m1" VJ_IQ_EXACT=1
     VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SWEEP_REPS=21 "$B/iq" --no-fallback)
"${cmd[@]}" --dry "${args[@]}"
cmd+=(--verify-sweep "${args[@]}")
python3 -I "$P/preflight.py" "${cmd[@]}"
if [[ $N == --cpu ]]; then exit 0; fi
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 10; done
VJ_LANE=onelayer "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:?describe the decision}" -p onelayer-m1-copycut "$N" -- "${cmd[@]}"
