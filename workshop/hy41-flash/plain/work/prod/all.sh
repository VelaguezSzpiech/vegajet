#!/bin/bash
# all.sh   bit test of the eight products: layer kinds and expert formats, then the control with the pieces of full64
cd "$(dirname "$0")"; S=../../../sim.sh
run() { while read -r l k m; do $S timeout 3000 python3 -B bits.py $l $k $m > bits-$l-$k${m:+-$m}.log 2>&1; done; }
run <<< $'0 sparse\n1 sparse\n30 window full64' & run <<< $'11 window\n17 sparse full64' & run <<< $'17 sparse\n20 window' & wait
grep -hE '^(LAYER|CONTROL)' bits-*.log
