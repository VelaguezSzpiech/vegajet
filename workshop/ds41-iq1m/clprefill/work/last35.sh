#!/bin/bash
# last35: whole prompt, five alternating pairs, address check in round 0. Arms: 0 base, fa everything of side1, ea the same with the output product per owner (without bit 10), 2ea + inputs four tokens ahead
cd "$(dirname "$0")"; . ./env.sh
for i in $(seq 120); do VJ_LANE=clprefill ../../card.sh -p iq-tile-four-ahead,iq-tile-launch-ends,iq-tile-last-layer,iq-tile-second-queue -c 0,1,2 -t 300 -d "Compares reading a 1200-token prompt as before with the three proven speedups together and with a kernel that loads its inputs earlier; results must stay identical" last35 -- env VJ_CODE_VRAM=1 VJ_IQ_TILE_ARMS=0,fa,ea,2ea VJ_IQ_REPS=5 "$PWD/pre35/iq_tile_prefill" "$G" "$P" "$PWD/pre35/mod" "$PWD/in/fit-code.in" 1280 1200 > last35.out 2>&1; rc=$?; grep -qE "goes first|try later|already has" last35.out || break; sleep 20; done
echo "last35 rc=$rc"; grep -E "MEASURED|identical" cards/last35.log | cut -c1-260; tail -n 3 last35.out | cut -c1-300
