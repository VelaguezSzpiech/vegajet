#!/bin/bash
# tile64.sh --cpu|NAME BUILD : 65,536 real words through the prompt tiles, float only (fa:0, replay 384), then 8 needles, then the fork; tools/iq_tile_long.cpp.
# At most 300 s a run; the state is written every 8,192 words. "PARTIAL" = the same command with a new NAME goes on (reading, needles and fork each in the run where they fit).
# READING RULES, fixed on 25 Dec 2026 before the first run. There is NO 64-row reference of the whole text (45 min of card time). A pass needs ALL of:
#  1. tile20 (n20k, float) passed with the same core source. This script asks for its .done file; its PASS lines are read by hand.
#  2. Fork: from ONE whole state at word 64,256 the last 1,280 words go once through a tile and once through the 64-row path. Keys and KV of layers 2, 8, 14, 20 for these
#     words and the windows of layers 0-19 within the limits of tools/iq_tile_state_cmp.hpp (the PERMANENT ones of WAVE1.md, fixed before this run); older rows equal byte for byte. This is the direct test of the
#     scores in groups (layers 2, 8, 14 have more than 16,384 keys here) at full depth.
#  3. All 8 needles FOUND, every word, greedy. Five of them (from 32,790 on) were read by tiles that score in groups.
#  4. No fault, no heat stop counted as a result, "tile long PASS" at the end.
# One needle missed = no pass, no second try with the same text. Then the question is asked at 32,768 and 49,152 words too, to see where it is lost; 1fe cannot repair it.
# NOT shown by a pass: how far small differences add up over the whole text against the 64-row path. Rule 2 starts both ways from a state made by tiles, rule 3 sees only large errors.
# The speed counts tiles only; rests and Engram rows from disk are printed beside it.
set -euo pipefail; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; N=$1; B=$PWD/b/$2; T=n64k; ST=/srv/dev-bulk/vj-ds41-swarm/clctx-state
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
[[ ! -s $B/diff ]] || { echo "build from committed source first"; exit 2; }
for f in core ops include; do git -C tile diff --quiet aa4518ab "$(cat $B/commit)" -- $f || { echo "$f is not that of the n20k run (aa4518ab)"; exit 2; }; done
cmd=(taskset -c 0-8,12-20 env VJ_CODE_VRAM=1 VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_TILE_ARMS=fa:0 VJ_TILE_STATE="$ST/tile-$2-$T" VJ_TILE_FORK=1280
  VJ_LONG_SEC=230 VJ_LONG_END=275 VJ_LONG_KEEP=8192 VJ_SPEC_ENGRAM=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 VJ_SPEC_HASH=$P/main/src/tests/data/engram_hash_tables.bin
  "$B/iq_tile_long" "${G[0]}" "$P/iq1s/work/place/S302.place" "$(realpath $B/mod)" "$PWD/long/$T")
DRY=1 "${cmd[@]}" 2>&1 | tail -2
python3 -I "$P/preflight.py" "${cmd[@]}"; [[ $N != --cpu ]] || exit 0
[[ $(cat $ST/tile-long8-n20k.fa-0.done 2>/dev/null) == "4 4" ]] || { echo "rule 1: the float arm of n20k has not passed"; exit 2; }
until awk '/MemAvailable/{exit !($2 >= 41*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=${LANE:-clctx} "$P/card.sh" -c 0,1,2 -t 300 -d "${VJ_DESC:-Reads 65,536 real words with the fast prompt path and asks for eight hidden facts}" -m "${VJ_WHY:-exact: prompt tiles over 65,536 words, last words against the 64-row path from one state and eight needles with answers fixed before, no speed claim}" "$N" -- "${cmd[@]}"
