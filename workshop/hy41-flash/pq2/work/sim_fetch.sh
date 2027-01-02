#!/bin/bash
# same probe, three simulations: 128 rows, then 96 and 128 rows with code coming from card memory (fetch 545)
W=$(cd "$(dirname "$0")" && pwd); O=/srv/dev-bulk/builds/hy41/pq2; mkdir -p $W/fetch
for c in "128 0" "96 545" "128 545" "96 100"; do set -- $c
  $W/../../sim.sh timeout 1200 env VJ_ALLOW_GPU=1 SIM_PAR="{\"fetch\": $2}" SUMMARY=$W/fetch/r$1-f$2.json /srv/dev/projects/irongate/sim/forecast $O/hy41_prefill_overlap --mod $O/mod --rows $1 --rounds 1 --loop > $W/fetch/r$1-f$2.log 2>&1; echo "$c rc=$?"
done; echo ALL DONE
