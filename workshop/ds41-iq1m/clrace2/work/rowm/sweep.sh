#!/bin/bash
# after the first forecasts: groups per unit 1..4 for every shape, one log
cd "$(dirname "$0")"
while pgrep -f "rowm/probe" >/dev/null; do sleep 5; done
for p in 1 2 3 4; do for m in "m2_84 2" "m3_128 3"; do set -- $m; for i in 0 1 2 3 4 5 6; do echo "== $1 PER=$p mode $i"; PER=$p TAG=p$p.$i ./sim.sh $1 $2 $i | grep -E "VERIFY|FAILED|_row|_m6_"; done; done; done > out/sweep.log 2>&1
