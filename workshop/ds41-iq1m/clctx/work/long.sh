#!/bin/bash
# long.sh --cpu|NAME BUILD TEXT WORDS : real text long/TEXT.ids with needles (WORDS 0 = all), both arms of the index scan (idxbatch off, on).
# One call = one run of at most 300 s: load about 71 s, then at most SEC (195) seconds of reading with rests, state kept every
# 1,024 words; the questions follow when the text is complete and they fit before second END (285), else the next call asks them. "LONG PARTIAL" in the log = call again with a new NAME, it continues. Complete = "MEASURED LONG RESULT" for arm 0 and arm 1 and rc=0.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; N=$1; B=$PWD/b/$2; S=${STATE:-/srv/dev-bulk/vj-ds41-swarm/clctx-state/$3.state}; mkdir -p "$(dirname "$S")"
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ! -s $B/diff ]] || { echo "build from committed source first"; exit 2; }
m1=0x5f597ffe; m6=0x5f5b5ffe; x=0x2000000000000 # x = idxbatch, bit 49
cmd=(taskset -c 0-8,12-20 env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=2 VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
  VJ_LONG_M1=$m1,$(printf 0x%x $((m1|x))) VJ_LONG_M6=$m6,$(printf 0x%x $((m6|x)))
  VJ_LONG_STATE="$S" VJ_LONG_SEC=${SEC:-195} VJ_LONG_END=${END:-285} VJ_LONG_REST=${REST:-448,20000} VJ_LONG_COOL=${COOL:-54,56} VJ_LONG_HOT=${HOT:-66,74} VJ_LONG_KEEP=${KEEP:-1024} VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/main/src/tests/data/engram_hash_tables.bin
  ${EXTRA:-} "$B/iq" --no-fallback --long "${G[0]}" "$P/iq1s/work/place/S302.place" "$(realpath $B/mod)" "$PWD/long/$3" $4)
python3 -I "$P/preflight.py" "${cmd[@]}"; [[ $N != --cpu ]] || exit 0
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=${LANE:-clctx} "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:-Real text with facts hidden at fixed places: does the model find every one, with one and six words per step}" -m "${VJ_WHY:-exact: real text past 2,000 words, needles against answers fixed before, no speed claim}" "$N" -- "${cmd[@]}"
