#!/bin/bash
# batch.sh LIST: lines "NAME M LS MODES..."; one forecast after another, results in out/NAME.b.txt
cd "$(dirname "$0")"; while read -r n m ls modes; do [ -n "$n" ] || continue; LANE=$ls TAG=b ./sim.sh $n $m $modes > out/$n.b.txt 2>&1 < /dev/null; done < "$1"
