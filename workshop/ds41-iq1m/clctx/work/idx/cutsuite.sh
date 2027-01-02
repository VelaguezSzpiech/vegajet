#!/bin/bash
# cutsuite.sh CUT : forecasts (cut_ROWS_RATIO.json) and all bit cases -> cutcpu.log
cd "$(dirname "$0")"; n=$1; run() { SUMMARY=${2:+$PWD/cut_$2.json} ./cutsim.sh $n $1 > q_$1.log 2>&1; }; rm -f q_*.log
for c in 1,523928,2,0:1_2 1,523928,1,0:1_1 3,523928,2,0:3_2 3,523928,1,0:3_1; do run ${c%:*} ${c#*:} & done; wait
for c in 6,523928,2,0:6_2 6,523928,1,0:6_1; do run ${c%:*} ${c#*:} & done; wait
(for c in 1,523928,2,1 1,523928,2,2 2,393300,2,3 3,196700,2,4 2,300001,1,1; do run $c; done) & (for c in 4,131072,2,5 5,98400,2,6 6,98305,2,1 4,131000,2,2 6,131069,1,4; do run $c; done) &
(for c in 2,262144,2,7 1,400001,2,6 4,99999,2,4 3,131071,1,5; do run $c; done) & (for c in 6,100001,2,3 1,524287,2,4 1,524280,1,2 2,196609,2,0 5,100000,1,3; do run $c; done) & wait
{ echo "kernel $(sha256sum < $n.hsaco | cut -c1-12), sim-bankmask"; cat q_*.log | grep -v "^PASS all\|^FORECAST"; echo "cases $(cat q_*.log | grep -c 'packs differ') bit-equal $(cat q_*.log | grep -c 'PASS bitEq=1 packs')"; echo END; } > cutcpu.log
