#!/bin/bash
# sums.sh NAME : the four forecasts the proof reads -> sum_*.json
cd "$(dirname "$0")"; export FIVE=1; for x in "1200 6,24,20,1200" "1m 6,24,512,1047920" "3r1200 3,24,20,1200" "3r1m 3,24,512,1047920"; do set -- $x; SUMMARY=$PWD/sum_$1.json ./simc.sh ${N:?} $2; done > sums.log 2>&1; echo END >> sums.log
