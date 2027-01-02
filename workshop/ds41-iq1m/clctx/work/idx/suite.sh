#!/bin/bash
# suite.sh NEW : forecasts for the proof (sum_*.json) and all bit cases -> cpu.log
cd "$(dirname "$0")"; n=$1; run() { SUMMARY=${2:+$PWD/sum_$2.json} ./sim.sh $n $1 > r_$1${SPREAD:+_$SPREAD}.log 2>&1; }
for set in "s,1,174592 s,3,174592 s,6,174592 s,1,349184" "s,3,349184 s,6,349184" ; do for c in $set; do run $c ${c//,/_} & done; wait; done
export SPREAD=3; for c in l,1,174592 l,3,174592 l,6,174592; do run $c ${c//,/_} & done; wait; export SPREAD=9; for c in l,1,174592 l,3,174592 l,6,174592 l,5,20003; do run $c & done; wait; unset SPREAD
(for c in s,1,700 s,2,64 s,2,5000 s,4,300 s,5,20001 s,6,16385; do run $c; done) & (for c in l,2,20001 l,4,16390 l,2,30007; do run $c; done) &
(for c in t,6,16384,0 t,2,16384,1 t,1,16384,2 t,1,16384,3 t,2,16384,4 t,3,16384,5; do run $c; done) & (for c in t,2,300,0 t,1,512,0 t,1,513,2 t,1,1,0 t,2,16383,1 t,2,2049,4 t,1,4097,5; do run $c; done) & wait
{ echo "kernel $(sha256sum < $n.hsaco | cut -c1-12), sim-bankmask"; cat r_*.log | grep -v "^PASS real\|FORECAST"; echo "cases $(cat r_*.log | grep -cE '^[slt],.*scores differ') bit-equal $(cat r_*.log | grep -cE '^[slt],.*PASS bitEq=1')"; } > cpu.log; rm r_*.log; echo END >> cpu.log
