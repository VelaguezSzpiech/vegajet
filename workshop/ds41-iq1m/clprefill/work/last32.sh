#!/bin/bash
# last32: whole prompt, base / last layer for the last row alone / + fewer launch ends (gate/up of a wave, output product of a strip, BF16 with 8), 5 alternating pairs. Merged build pre32 (address check on in round 0) on staging c0eaeaf9
cd "$(dirname "$0")"; . ./env.sh
for i in $(seq 120); do VJ_LANE=clprefill ../../card.sh -p iq-tile-last-layer,iq-tile-launch-ends -c 0,1,2 -t 300 -d "Compares reading a 1200-token prompt as before, with the last layer computed for the last row only, and with fewer separate launches; results must stay identical" last32 -- env VJ_CODE_VRAM=1 VJ_IQ_TILE_ARMS=0,2,3a VJ_IQ_REPS=5 "$PWD/pre32/iq_tile_prefill" "$G" "$P" "$PWD/pre32/mod" "$PWD/in/fit-code.in" 1280 1200 > last32.out 2>&1; rc=$?; grep -qE "goes first|try later|already has" last32.out || break; sleep 20; done
echo "last32 rc=$rc"; grep -E "MEASURED|identical" cards/last32.log | cut -c1-260; tail -n 3 last32.out | cut -c1-300
