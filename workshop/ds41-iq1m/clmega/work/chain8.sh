#!/bin/bash
# Submits the mega8 runs one after the other, each as soon as this lane has fewer than two waiting jobs (its limit).
cd "$(dirname "$0")"
free(){ while [ "$(gpuq status | grep -cE '"purpose": "lane-clmega-')" -ge 2 ] || [ "$(systemctl --user list-units 'clmega-mega7-strict*' --no-legend | wc -l)" -ge 2 ]; do sleep 10; done; }
go(){ free; VJ_DESC="$3" bash mega8.sh "$1" "$2" $4 > "tmp/$1.out" 2>&1 & sleep 25; }
go mega8-exact1200 1200 'Decides whether one launch for the expert work of all six words makes a whole step faster at 1200 tokens with identical results, exact checks first.'
go mega8-exact16 16 'Decides whether one launch for the expert work of all six words makes a whole step faster at 16 tokens with identical results, exact checks first.'
go mega8-trace-p1200 1200 'Shows where the time of the newest combined step goes at 1200 tokens and records the arguments of every launch for the simulator check.' trace
wait
