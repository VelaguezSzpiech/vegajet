#!/bin/bash
# read_prose.sh --cpu|NAME : reads the prose text long/p12k.ids (12,288 words) with clctx's reader (build long3, unchanged) and keeps the state in clrace3-state/p12k.state.
# Same limits and rests as clctx/work/long.sh; about three calls with new names until "MEASURED LONG RESULT". KIND = reason for the gate, given by the supervisor.
set -euo pipefail
cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; N=$1; B=$P/clctx/work/b/long3; S=/srv/dev-bulk/vj-ds41-swarm/clrace3-state/p12k.state; m1=0x5f597ffe; m6=0x20005f5b5ffe
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
cmd=(taskset -c 0-8,12-20 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=1 VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_LONG_M1=$m1 VJ_LONG_M6=$m6
  VJ_LONG_STATE="$S" VJ_LONG_SEC=195 VJ_LONG_END=285 VJ_LONG_REST=448,20000 VJ_LONG_COOL=54,56 VJ_LONG_HOT=66,74 VJ_LONG_KEEP=1024 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/main/src/tests/data/engram_hash_tables.bin
  "$B/iq" --no-fallback --long "${G[0]}" "$P/iq1s/work/place/S302.place" "$(realpath $B/mod)" "$PWD/long/p12k" 0)
python3 -I "$P/preflight.py" "${cmd[@]}"; [[ $N != --cpu ]] || exit 0
VJ_LANE=${VJ_LANE:-clrace3} "$P/card.sh" -c 0,1,2 -t 300 -d "Reads a real prose text of 12,000 words once and keeps it, so that drafts can be tested on it" -m "${KIND:?reason for the gate}" "$N" -- "${cmd[@]}"
