#!/bin/bash
# lists19.sh [POS...]: launch lists of the merged build (c19, m21), 2 to 6 rows, one expert order; off = today's draft arm, on = plus gudeal, downtyped, gurowsq1, downtoks,
# all = on plus csarows (longchain: the recorder has no rule for long_sel). Order, lost and bounds. Output: lists19-POS.log
cd /srv/dev/projects/ds41-iq1m/clrace3/src; W=../work; export MOD=$PWD/$W/mod/m21 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1
B=$((0x20005f5b5ffa)); N4=$((B|1<<62|1<<43|1<<33|1<<36)); A=$((N4|1<<53))
for p in "$@"; do for m in ${ROWS:-2 3 4 5 6}; do for v in off on all; do x=$B; [ $v = on ] && x=$N4; [ $v = all ] && x=$A; n=m$p.$m.$v; rm -f $W/tmp/lo/$n.tsv*; echo "== $p rows $m $v"; N=1 bash $W/list.sh $p $m $x $n
python3 -I ../../clctx/src/tests/bounds_check.py $W/tmp/lo/$n.tsv.buf | tail -1 | cut -c1-200; cut -f2 $W/tmp/lo/$n.tsv | grep -E "^(gu|down)_|csa_rows|long_sel" | sort | uniq -c | awk '{printf "%s %s; ",$2,$1}'; echo; done; done > $W/lists19-$p.log 2>&1; echo DONE >> $W/lists19-$p.log; done
