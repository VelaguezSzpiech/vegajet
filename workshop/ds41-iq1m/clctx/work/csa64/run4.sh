#!/bin/bash
# run4.sh NAME CASE... : up to four forecasts at once, then the result lines
n=$1; shift; while [ $# -gt 0 ]; do for c in "${@:1:4}"; do ./simc.sh $n $c > ${n}_$c.log 2>&1 & done; wait; shift $(( $# < 4 ? $# : 4 )); done
for f in ${n}_*.log; do grep -hE "^M=" $f | cut -c1-75; grep -hE "rows_p|csa_m6" $f | cut -c1-120; grep -hiE "FAILED|error" $f | head -2; done
