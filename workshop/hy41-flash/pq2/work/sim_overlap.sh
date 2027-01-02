#!/bin/bash
# Simulated probe, one card sending to itself: every address of every kernel, values, times without a link
W=$(cd "$(dirname "$0")" && pwd); O=/srv/dev-bulk/builds/hy41/pq2
$W/../../sim.sh timeout 1500 env VJ_ALLOW_GPU=1 SUMMARY=$W/overlap-sim.json /srv/dev/projects/irongate/sim/forecast $O/hy41_prefill_overlap --mod $O/mod --rows 96 --rounds 1 --loop > $W/overlap-sim.log 2>&1; echo "rc=$?" >> $W/overlap-sim.log
