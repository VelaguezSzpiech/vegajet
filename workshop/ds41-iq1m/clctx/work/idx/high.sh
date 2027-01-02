#!/bin/bash
# high.sh SCAN CUT LOG : every probe case with buffers whose low address half has bit 31 set (0x80000000) and with buffers across a 4 GB border (0xffe00000)
cd "$(dirname "$0")"; s=$1; c=$2; export WK=3
r() { HIGH=$1 MEM_GB=12 SPREAD=${3:-3} ./$4.sh $5 $2 > hi_$1_$4_${2// /+}.log 2>&1; }; rm -f hi_*.log
(for k in s,1,700 s,3,20000 s,6,20000 l,1,174592; do r 0x80000000 $k 3 sim $s; done) & (for k in l,3,174592 l,6,174592 l,6,20000 t,6,16384,1; do r 0x80000000 $k 9 sim $s; done) &
(for k in s,6,20000 s,2,40000 l,4,174592 t,3,9000,2; do r 0xffe00000 $k 3 sim $s; done) & wait
(for k in 1,400001,2,0 3,131072,1,1; do r 0x80000000 $k 0 cutsim $c; done) & (for k in 6,131072,1,2; do r 0x80000000 $k 0 cutsim $c; done) & (for k in 6,131072,2,0 1,400001,1,4; do r 0xffe00000 $k 0 cutsim $c; done) & wait
{ echo "scan $(sha256sum < $s.hsaco | cut -c1-12) cut $(sha256sum < $c.hsaco | cut -c1-12)"; for f in hi_*.log; do echo "$f: $(grep -m1 -E 'PASS bitEq|FAIL' $f | cut -c1-150 | grep . || echo "FAIL no result") | $(grep -cE 'SIMULATOR (FAILED|WARNING)' $f) simulator failures"; done; echo "cases $(ls hi_*.log | wc -l) bit-equal $(grep -lE "PASS bitEq=1" hi_*.log | wc -l)"; echo END; } > $3
