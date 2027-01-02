#!/bin/bash
# usage: arms.sh TAG BASEBUILD NEWBUILD [POS...]   A B B A whole steps per position, 41 reps, exact check, 31.5 GiB place
P=/srv/dev/projects/ds41-iq1m; t=$1 A=$2 B=$3; shift 3; export PLACE=$P/iq1s/work/place/S315.place
for pos in ${@:-16 1200}; do i=0
  for arm in A B B A; do i=$((i+1)); b=$A; [ $arm = B ] && b=$B; n=cl_${t}_${pos}_$i$arm
    [ -e $P/main/work/cards/$n.log ] && continue
    x="VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_SWEEP_REPS=41 VJ_IQ_EXACT=1"; [ $pos -gt 448 ] && x="$x VJ_IQ_PAUSE_SEC=45"
    echo "== $n $b"; bash $P/main/work/step/run.sh $b $n $pos $x | grep -a 'SPREAD\|EXACT\|FAIL\|refused\|NO-FALL'
  done
  python3 -I $P/clint/work/cmp.py $t $pos
done
