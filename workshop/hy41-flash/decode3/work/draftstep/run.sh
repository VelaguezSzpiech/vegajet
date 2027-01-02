#!/bin/bash
# run.sh OUT ARM "CARDS" [MOD]   every distinct launch of one draft step (32 pools) on the simulator, one kernel a process; OUT/cC/KERNEL.{json,log}
E=/srv/dev-bulk/builds/hy41/decode3/draftstep; W=/srv/dev/projects/hy41-flash/decode3/work/draftstep; o=$W/$1; a=$2; M=${4:-/srv/dev-bulk/builds/hy41/split9/engg/mod}; export SIM_WORKERS=1
for c in $3; do mkdir -p $o/c$c; [ -s $o/c$c/list ] || /srv/dev/projects/hy41-flash/sim.sh timeout 300 /srv/dev/projects/irongate/sim/forecast $E/simstep $M $E/p32.dfin $a $c none > $o/c$c/list 2>&1
  for k in $(sed -n 's/^COUNT \([a-z0-9A-Z_]*\)@.*/\1/p' $o/c$c/list | sort -u | grep -v draft_append); do      # append: endless in simulator d6476e8ccf61, measured value instead
    [ -s $o/c$c/$k.ok ] && continue
    SUMMARY=$o/c$c/$k.json /srv/dev/projects/hy41-flash/sim.sh timeout 600 /srv/dev/projects/irongate/sim/forecast $E/simstep $M $E/p32.dfin $a $c $k > $o/c$c/$k.log 2>&1; r=$?; [ $r = 0 ] && echo ok > $o/c$c/$k.ok || echo "FAIL $c $k rc=$r"; done; done; echo "done $1"
