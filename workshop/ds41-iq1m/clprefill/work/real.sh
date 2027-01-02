#!/bin/bash
# VJ_DESC="what and why" real.sh NAME SEC BUILD "ENV..." INPUTS TILE N[,N] [REF]   Real-model run. Waits for 40 GiB of free RAM; if the queue
# drops the job before it started (cards not drained, wait over) it queues again as NAMEb, NAMEc, ...
cd /srv/dev/projects/ds41-iq1m/clprefill/work; . ./env.sh; IN=$PWD/in; n=$1 t=$2 b=$3 e=$4; shift 4
f=$(echo "$1" | sed -E "s#[^,+]+#$IN/&.in#g"); shift
for s in "" b c d e f; do
  for i in $(seq 1 1500); do
    VJ_LANE=clprefill TAIL=400 $C -c 0,1,2 -t $t $n$s -- env $e $PWD/$b/iq_tile_prefill $G $P $PWD/$b/mod $f "$@" > $n.out 2>&1; rc=$?
    grep -q "^REFUSED: the combined run" $n.out && { sleep 60; continue; } # the integration goes first: wait for it
    [ $rc = 3 ] || break; sleep 4
  done
  grep -qE "DERIVED|MEASURED|peak memory" cards/$n$s.log && break; sleep 10
done
echo "run $n$s"; grep -vE "manifest ok|waiting" $n.out | cut -c1-420 | tail -45; exit $rc
