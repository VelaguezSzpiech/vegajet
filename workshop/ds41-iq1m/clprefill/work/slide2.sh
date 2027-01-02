#!/bin/bash
# slide2: exactness only, no speed claim: the whole prompt with every buffer at another start address (VJ_VA_SLIDE=1), before last33_join
cd "$(dirname "$0")"; . ./env.sh
for i in $(seq 120); do VJ_LANE=clprefill ../../card.sh -m "exact: all buffers at another start address, results against the usual one" -c 0,1,2 -t 300 -d "Checks that a 1200-token prompt gives identical results when all buffers start at another address; no speed test" slide2 -- env VJ_CODE_VRAM=1 VJ_IQ_TILE_ARMS=0,2 VJ_IQ_REPS=2 VJ_VA_SLIDE=1 "$PWD/pre33/iq_tile_prefill" "$G" "$P" "$PWD/pre33/mod" "$PWD/in/fit-code.in" 1280 1200 > slide2.out 2>&1; rc=$?; grep -qE "goes first|try later|already has" slide2.out || break; sleep 20; done
echo "slide2 rc=$rc"; grep -E "MEASURED|identical" cards/slide2.log | cut -c1-260; tail -n 3 slide2.out | cut -c1-300
