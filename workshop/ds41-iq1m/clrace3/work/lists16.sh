#!/bin/bash
# lists16.sh : launch lists with flags off / flagpeer / both, all checks; result work/lists16.log
cd /srv/dev/projects/ds41-iq1m/clrace3/src; W=../work; export MOD=$PWD/$W/mod/m18pf
bash $W/list_build.sh 2>&1 | grep -E "error|undefined"
for v in "12498 0x2000df597ffa 1" "12499 0x2000df597ffa 1" "12498 0x20005f5b5ffa 6"; do set -- $v; for b in off peer both; do case $b in off) x=0;; peer) x=$((1<<61));; both) x=$((3<<60));; esac; n=$1.$3.$b; echo "== $n"; rm -f $W/tmp/lo/$n.tsv*; N=1 bash $W/list.sh $1 $3 $(($2|x)) $n; python3 -I tests/path_check.py $W/tmp/lo/$n.tsv | cut -c1-200 | { [ $b = both ] && tail -12 || tail -1; }; [ $b = off ] || python3 -I ../../clctx/src/tests/same_math.py $W/tmp/lo/$1.$3.off.tsv.buf $W/tmp/lo/$n.tsv.buf | tail -2
python3 -I ../../clctx/src/tests/bounds_check.py $W/tmp/lo/$n.tsv.buf | tail -2 | cut -c1-200; done; done; echo DONE
