#!/bin/bash
# all.sh   bit test of vj_hy41_pre_diag_v2: layer kinds, expert formats, Engram, layer 0; then the control with other pieces
cd "$(dirname "$0")"; S=../../../sim.sh
run() { while read -r l k m; do $S timeout 5000 python3 -B bits.py $l $k $m > bits-$l-$k${m:+-$m}.log 2>&1; done; }
run <<< $'0 sparse\n30 window full64\n1 sparse full64' & run <<< $'11 window\n17 sparse' & run <<< $'1 sparse\n20 window\n0 sparse full64' & wait
grep -hE '^(LAYER|CONTROL)' bits-*.log
