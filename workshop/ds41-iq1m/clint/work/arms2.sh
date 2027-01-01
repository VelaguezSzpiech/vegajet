#!/bin/bash
# usage: arms2.sh TAG BASEBUILD NEWBUILD POS ARMS...   e.g. arms2.sh flow ov_a ov_b 16 1A 2B ; retries a lost queue place
P=/srv/dev/projects/ds41-iq1m; t=$1 A=$2 B=$3 pos=$4; shift 4; export PLACE=$P/iq1s/work/place/S315.place
for a in "$@"; do b=$A; [[ $a = *B ]] && b=$B; n=cl_${t}_${pos}_$a; f=$P/main/work/cards/$n.log
  for try in 1 2 3 4 5 6; do
    grep -qa 'prefill comparison' $f 2>/dev/null && break
    [ -e $f ] && mv $f $f.lost$try
    x="VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_SWEEP_REPS=41 VJ_IQ_EXACT=1"; [ $pos -gt 448 ] && x="$x VJ_IQ_PAUSE_SEC=45"
    bash $P/main/work/step/run.sh $b $n $pos $x >/dev/null 2>&1
  done
  echo "== $n $b"; grep -a 'SPREAD m=[16] \|EXACT m=6\|prefill comparison\|refused\|NO-FALL' $f | cut -c1-200
done
python3 -I $P/clint/work/cmp.py $t $pos
