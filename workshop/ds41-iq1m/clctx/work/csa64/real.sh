#!/bin/bash
# real.sh NAME : bit comparison on captured model data -> real.log
cd "$(dirname "$0")"; export FIVE=1; for f in ../../../clattn/work/csa/real/*.fast.bin; do for x in "0 6,24,250,1200" "24 6,16,250,1200" "40 3,24,250,1200" "0 5,24,100,1200"; do set -- $x $1; echo "$(basename $f) heads from $1"; REALF=$f FIRST=$1 ./simc.sh ${N:?} $2; done; done > real.log 2>&1; echo END >> real.log
