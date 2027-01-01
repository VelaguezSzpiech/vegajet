#!/bin/bash
# simset.sh CASE ARM OUT KERNEL[,KERNEL]...   launches of a whole draft step on the simulator, one process per kernel group (700 MiB limit)
cd /srv/dev/projects/hy41-flash/draft/work; b=/srv/dev-bulk/builds/hy41/draft; c=$1; a=$2; o=sim20/$3; shift 3; mkdir -p $o; export SIM_WORKERS=4
for k in "$@"; do n=${k%%,*}; [ -s $o/$n.ok ] && continue
  SUMMARY=$PWD/$o/$n.json ../../sim.sh timeout 1500 /srv/dev/projects/irongate/sim/forecast $b/tp/simstep $b/tp/mod $b/cases/$c.dfin $a 0 $k > $o/$n.log 2>&1; r=$?
  echo "$c $a $n rc=$r"; [ $r = 0 ] && echo ok > $o/$n.ok; done
