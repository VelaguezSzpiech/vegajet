#!/bin/bash
# final.sh   engine of the merged branch, lists, whole-model replay
K=/srv/dev/projects/hy41-flash/split/work/krow; cd $K
bash ebuild.sh > ebuild.log 2>&1; grep -q "^rc 0" ebuild.log || exit 1
../../../heavy.sh bash lists.sh > lists.log 2>&1
./replay-krow.sh 127 > replay.out 2>&1; echo "rc $?"
