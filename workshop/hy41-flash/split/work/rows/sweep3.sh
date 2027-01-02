#!/bin/bash
# sweep3.sh TAG FMT GRID...   one simulation per slot request, so that others get their turn
cd /srv/dev/projects/hy41-flash/split/work/rows; t=$1; f=$2; shift 2
for g in "$@"; do TAG=$t bash ../../../sim.sh timeout 700 bash gridsweep2.sh $f $g > sw-$t-$f-$g.out 2>&1; done
