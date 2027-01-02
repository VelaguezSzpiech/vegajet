#!/bin/bash
# Submits the mega10 runs one after the other, each as soon as this lane has fewer than two waiting jobs (its limit).
cd "$(dirname "$0")"
until ! /usr/local/sbin/gpuq-card-reset --status 2>&1 | grep -q "STOPPED"; do sleep 15; done; sleep 20
free(){ while [ "$(gpuq status | grep -cE '"purpose": "lane-clmega-')" -ge 2 ] || [ "$(systemctl --user list-units 'clmega-none*' --no-legend | wc -l)" -ge 2 ]; do sleep 10; done; }
go(){ free; VJ_DESC="$3" bash mega10.sh "$1" "$2" $4 > "tmp/$1.out" 2>&1 & sleep 25; }
go mega10b-p1200 1200 'Compares whole answer steps at 1200 tokens: today, newest build, and newest build with the list of chosen old positions kept on each card. Exact results are checked first.'
go mega10b-p16 16 'Compares whole answer steps at 16 tokens: today, newest build, and newest build with the list of chosen old positions kept on each card. Exact results are checked first.'
wait
