#!/bin/sh
# gq.sh PURPOSE MAXSEC cmd...: queue for all three cards; retry only when no grant was given (cards busy or not drained yet)
p=$1; m=$2; shift 2
bash /srv/dev-bulk/builds/m5n/wins/work/yield.sh
for i in 1 2 3 4 5 6; do
  /srv/dev-bulk/builds/m5n/gq3.sh $p $m "$@" 2> gq_$p.err; rc=$?
  if [ $rc -ne 0 ] && grep -qE 'not drained|no grant' gq_$p.err; then sleep 8; continue; fi
  break
done
tail -2 gq_$p.err; echo "rc=$rc after try $i"
