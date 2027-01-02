#!/bin/bash
# all.sh NEW [MODES]: one line per shape: old, new, all bits equal
cd "$(dirname "$0")"; n=$1; shift
for m in ${@:-0 1 2 3 4 5 6}; do ./sim.sh $n $m > w_${n}_$m.txt; awk -v n=$n '/bitEq/{s=$1; b=$NF; d=$5} /q5k_row1_f32/{o=$4} /^q5k_r|r64_row1/{k=$4; r=$5" "$6" "$7" "$8} END{printf "%-6s %-5s old %6.2f new %6.2f  %+6.2f  %s (%s)\n",n,s,o,k,k-o,b,r}' w_${n}_$m.txt; done
