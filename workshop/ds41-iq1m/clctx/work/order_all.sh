#!/bin/bash
cd "$(dirname "$0")"
for p in 262128 1047920; do for m in 1 6; do for a in off split chain chain+split; do echo "== $p rows $m $a"; N=${N:-4} bash order.sh $p $m $a; done; done; done
for p in 262128 1047920; do echo "== $p rows 6 chain+split OLD SPACE (lost_check must FAIL)"; N=8 bash order.sh $p 6 chain+split old; done
