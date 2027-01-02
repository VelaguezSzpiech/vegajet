#!/bin/bash
# Submits the mega9 runs one after the other, each as soon as this lane has fewer than two waiting jobs (its limit).
cd "$(dirname "$0")"
free(){ while [ "$(gpuq status | grep -cE '"purpose": "lane-clmega-')" -ge 2 ] || [ "$(systemctl --user list-units 'clmega-none*' --no-legend | wc -l)" -ge 2 ]; do sleep 10; done; }
go(){ free; VJ_DESC="$3" bash mega9.sh "$1" "$2" $4 > "tmp/$1.out" 2>&1 & sleep 25; }
go mega9-exact1200 1200 'Checks that the newest build with one launch for the expert work of six words still gives exact results at 1200 tokens, before it is merged.'
go mega9-exact16 16 'Checks that the newest build with one launch for the expert work of six words still gives exact results at 16 tokens, before it is merged.'
wait
