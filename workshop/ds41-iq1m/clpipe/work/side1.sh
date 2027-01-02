#!/bin/bash
# side1: whole 1,200-token prompt, 0 base / 2 last layer / 3a last layer + joined launches (clprefill) / fa the same + equal rows + second queue; pairs fa-3a decide this idea
cd "$(dirname "$0")"; . ./env.sh
VJ_LANE=clpipe ../../card.sh -p iq-tile-second-queue,iq-tile-launch-ends -c 0,1,2 -t 300 -d "Compares reading a 1200-token prompt as before with sending data between the cards while they calculate; results must stay identical" side1 -- env VJ_CODE_VRAM=1 VJ_IQ_TILE_ARMS=0,2,3a,fa VJ_IQ_REPS=3 "$PWD/b04/iq_tile_prefill" "$G" "$P" "$PWD/b04/mod" "$PWD/in/fit-code.in" 1280 1200 2>&1 | tail -n 150 > side1.out; echo "rc=${PIPESTATUS[0]}"; grep -E "MEASURED|identical|FAIL" cards/side1.log | cut -c1-330; tail -n 5 side1.out | cut -c1-400
