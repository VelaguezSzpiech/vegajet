#!/bin/bash
# side2: whole 1,200-token prompt, 8 switch sets in one load. fa-7a second queue alone, fa-ba equal rows alone, 10fa push behind the router product, 18fa + fewer groups, 1fa two chains in attention, 31fa all with the index
cd "$(dirname "$0")"; . ./env.sh
for i in $(seq 150); do VJ_LANE=clpipe ../../card.sh -p iq-tile-attention-chains,iq-tile-late-push,iq-tile-index-ahead -c 0,1,2 -t 400 -d "Compares reading a 1200-token prompt with the cards doing two things at once in more places; results must stay identical" side2 -- env VJ_CODE_VRAM=1 VJ_ALLOW_GPU=1 VJ_IQ_TILE_ARMS=${ARMS:-0,7a,ba,fa,10fa,18fa,1fa,31fa} VJ_IQ_REPS=5 "$PWD/b10/iq_tile_prefill" "$G" "$P" "$PWD/b10/mod" "$PWD/in/fit-code.in" 1280 1200 > side2.out 2>&1; rc=$?; grep -qE "goes first|try later|already has" side2.out || break; sleep 20; done
echo "rc=$rc"; grep -E "MEASURED|identical|FAIL" cards/side2.log | cut -c1-330; tail -n 6 side2.out | cut -c1-400
