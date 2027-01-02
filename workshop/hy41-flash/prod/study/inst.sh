#!/bin/bash
# inst.sh NAME..   puts prod/k/vj_hy41_NAME.hsaco into every module folder that has it, sees that it arrived, then sums, index and gate. (12-27: a copy that had not happened let a run with the old kernel count as one with the new.)
O=/srv/dev-bulk/builds/hy41/prod; P=/srv/dev/projects/hy41-flash; set -e
for n in "$@"; do f=vj_hy41_$n.hsaco; [ -s $O/k/$f ]; k=0; for d in mod pmod mall; do if [ -e $O/$d/$f ]; then cp --remove-destination $O/k/$f $O/$d/$f; cmp $O/k/$f $O/$d/$f; k=$((k+1)); fi; done; [ $k -ge 2 ] || { echo "$f is in $k folders"; exit 1; }; done
$P/prod/study/sums.sh $O/mod $O/pmod; python3 -B $P/pq2/work/tools/modindex.py $O/mall > $O/index_all.txt; python3 -B $P/pq2/work/tools/modindex.py $O/mod > $O/index.txt; $P/prod/study/gate.sh
