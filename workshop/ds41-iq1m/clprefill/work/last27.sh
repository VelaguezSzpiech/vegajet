#!/bin/bash
# last27: whole prompt, base / early experts / + last layer for the last row / + host work beside the cards, 4 alternating rounds
cd "$(dirname "$0")"; . ./env.sh
for i in $(seq 120); do VJ_LANE=clprefill ../../card.sh -p iq-tile-early-experts,iq-tile-last-layer -c 0,1,2 -t 290 -d "Compares reading a 1200-token prompt as before, with an earlier start of the experts, a shortened last layer and host work beside the cards; results must stay identical" last27 -- env VJ_CODE_VRAM=1 VJ_IQ_TILE_LAST_AB=1 VJ_IQ_REPS=4 "$PWD/pre27/iq_tile_prefill" "$G" "$P" "$PWD/pre27/mod" "$PWD/in/fit-code.in" 1280 1200 > last27.out 2>&1; rc=$?; grep -qE "goes first|try later|already has" last27.out || break; sleep 20; done
echo "last27 rc=$rc"; grep -E "MEASURED PREFILL|identical" cards/last27.log | cut -c1-200; tail -n 3 last27.out | cut -c1-300
