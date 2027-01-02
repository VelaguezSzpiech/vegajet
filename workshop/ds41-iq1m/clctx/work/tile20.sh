#!/bin/bash
# tile20.sh --cpu|NAME BUILD [TEXT] [ARMS] : real text long/TEXT.ids through the prompt tiles (replay 384), then its needles; tools/iq_tile_long.cpp.
# At most 300 s: load 20 to 71 s, then tiles with a rest before each until memory <= 54 and junction <= 56 C. "PARTIAL" = run the same command with a new NAME, it goes on.
# READING RULES, fixed before the first run (25 Dec 2026):
#  1. Every needle FOUND from the 64-row state (control). A miss there means the question path of this tool is wrong and nothing below counts.
#  2. float (fa:0): "MEASURED STATE ... PASS" (limits and reasons: tools/iq_tile_state_cmp.hpp) and all four needles FOUND. Both are needed.
#     The limits for keys and KV of layers 8, 14, 20 are the PERMANENT ones of WAVE1.md (approved by the user on 25 Dec 2026, after tile20b failed the old 0.10).
#  STATE=BUILD goes on with the state kept by another build. If it is complete, nothing is read again: the run judges the state and asks the needles (judge20.sh).
#  3. 1fe: needles and state are told; the verdict on 1fe is open (qual3), so it proves nothing here and cannot repair a miss of float.
#  4. Needles 3 and 4 lie behind word 16,384 and all choices of layers 24 to 36 go through the block choice: that is the new path.
#  5. The speed counts tiles only; rests and Engram rows from disk are printed beside it. No speed claim from this run.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; N=$1; B=$PWD/b/$2; T=${3:-n20k}; ST=/srv/dev-bulk/vj-ds41-swarm/clctx-state
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ! -s $B/diff ]] || { echo "build from committed source first"; exit 2; }
R=${REF-$ST/$T.state}; [[ -z $R || -s $R ]] || { echo "no reference state $R (REF= runs without)"; exit 2; }
cmd=(taskset -c 0-8,12-20 env VJ_CODE_VRAM=1 VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_TILE_ARMS="${4:-fa:0,fa:1fe}" VJ_TILE_STATE="$ST/tile-${STATE:-$2}-$T" VJ_TILE_REF="$R"
  VJ_LONG_SEC=${SEC:-230} VJ_LONG_END=${END:-270} VJ_LONG_KEEP=${KEEP:-8192} VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/main/src/tests/data/engram_hash_tables.bin
  "$B/iq_tile_long" "${G[0]}" "$P/iq1s/work/place/S302.place" "$(realpath $B/mod)" "$PWD/long/$T")
DRY=1 "${cmd[@]}" 2>&1 | tail -2
python3 -I "$P/preflight.py" "${cmd[@]}"; [[ $N != --cpu ]] || exit 0
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=${LANE:-clctx} "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:-Reads 20,480 real words with the fast prompt path past its old limit of 16,384 and asks for four hidden facts}" -m "${VJ_WHY:-exact: prompt tiles past 16,384 words, keys, KV and windows against the 64-row path and needles with answers fixed before, no speed claim}" "$N" -- "${cmd[@]}"
