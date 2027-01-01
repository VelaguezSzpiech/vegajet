#!/bin/bash
# lists17.sh: launch lists off / gudeal+downtyped+gurowsq1 for 2, 3, 4, 5, 6 rows with one expert order; order, lost, bounds; result work/lists17.log
cd /srv/dev/projects/ds41-iq1m/clrace3/src; W=../work; export MOD=$PWD/$W/mod/m19gd VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1
bash $W/list_build.sh 2>&1 | grep -E "error|undefined"
for m in 2 3 4 5 6; do for v in off on; do x=$((0x20005f5b5ffa)); [ $v = on ] && x=$((x|(1<<62)|(1<<43)|(1<<33))); n=g.$m.$v; rm -f $W/tmp/lo/$n.tsv*; echo "== $n"; N=1 bash $W/list.sh 12498 $m $x $n
python3 -I ../../clctx/src/tests/bounds_check.py $W/tmp/lo/$n.tsv.buf | tail -1 | cut -c1-200; cut -f2 $W/tmp/lo/$n.tsv | grep -E "^(gu|down)_" | sort | uniq -c | awk '{printf "%s %s; ",$2,$1}'; echo; done; done; echo DONE
