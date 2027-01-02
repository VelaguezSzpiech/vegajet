#!/bin/bash
# floor.sh --cpu|NAME BUILD : noise floor of the state comparison at n20k (tools/iq_state_floor.hpp, the reading rule stands there, fixed before the first run).
# Same tool path (iq --long), switches and placement as long.sh, which wrote n20k.state. At most 300 s: 72 s load, reading until second 245. "LONG PARTIAL" = the same command with a new NAME goes on.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; N=$1; B=$PWD/b/$2; ST=/srv/dev-bulk/vj-ds41-swarm/clctx-state
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ! -s $B/diff ]] || { echo "build from committed source first"; exit 2; }
cmd=(taskset -c 0-8,12-20 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_LONG_M1=0x5f597ffe,0x200005f597ffe VJ_LONG_M6=0x5f5b5ffe,0x200005f5b5ffe
  VJ_FLOOR_STATE="$ST/floor-$2" VJ_FLOOR_REF="$ST/n20k.state" VJ_FLOOR_TILE="$ST/tile-long8-n20k.fa-0.state,fa0000"
  VJ_LONG_SEC=245 VJ_LONG_REST=320,10000 VJ_LONG_COOL=54,56 VJ_LONG_HOT=64,70 VJ_LONG_KEEP=512 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/main/src/tests/data/engram_hash_tables.bin
  "$B/iq" --no-fallback --long "${G[0]}" "$P/iq1s/work/place/S302.place" "$(realpath $B/mod)" "$PWD/long/n20k" 0)
env -u VJ_ALLOW_GPU VJ_FLOOR_DRY=1 "${cmd[@]}" 2>&1 | tail -2
python3 -I "$P/preflight.py" "${cmd[@]}"; [[ $N != --cpu ]] || exit 0
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=${LANE:-clctx} "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:-Measures how far the slow exact prompt path moves away from itself when only the last bit of one input per word changes}" -m "${VJ_WHY:-exact: noise floor of the state comparison, 64-row path against itself and against prompt tiles, no speed claim}" "$N" -- "${cmd[@]}"
