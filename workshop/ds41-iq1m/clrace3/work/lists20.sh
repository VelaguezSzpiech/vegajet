#!/bin/bash
# lists20.sh [POS...]: launch lists of c19/m21 with dense p8 stored once (VJ_IQ_DENSE_P8=1): arms of the whole-step run: A = today's draft arm + csarows, B = A + gudeal, downtyped, gurowsq1, downtoks.
# LONG=1 adds arm L = B + unionorder, idxbatch, idxsplit20, idxsplitlow, longchain. Order, lost, bounds; one to six rows; output lists20-POS.log
cd /srv/dev/projects/ds41-iq1m/clrace3/src; W=../work; export MOD=$PWD/$W/mod/m21 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_DENSE_P8=1; [ -z "$LONG" ] || export VJ_LIST_SPLIT=1
N4=$((1<<62|1<<43|1<<33|1<<36))
for p in "$@"; do for m in ${ROWS:-1 2 3 4 5 6}; do B=$((0x20005f5b5ffa|1<<53)); [ $m = 1 ] && B=$((0x2000df597ffa|1<<53)); for v in A B ${LONG:+L}; do x=$B; [ $v = A ] || x=$((B|N4)); [ $v = L ] && x=$((x|1<<49|7<<56)); n=w$p.$m.$v; rm -f $W/tmp/lo/$n.tsv*; echo "== $p rows $m $v"; N=1 bash $W/list.sh $p $m $x $n
python3 -I ../../clctx/src/tests/bounds_check.py $W/tmp/lo/$n.tsv.buf | tail -1 | cut -c1-200; cut -f2 $W/tmp/lo/$n.tsv | grep -E "^(gu|down)_|csa_rows|long_sel|cut_|dense_q5k" | sort | uniq -c | awk '{printf "%s %s; ",$2,$1}'; echo; done; done > $W/lists20-$p.log 2>&1; echo DONE >> $W/lists20-$p.log; done
