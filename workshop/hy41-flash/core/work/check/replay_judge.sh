#!/bin/bash
# replays both loads of run_judge.sh with the final program object, k = 127
cd /srv/dev/projects/hy41-flash/core/work; O=/srv/dev-bulk/builds/hy41/core
for l in 2 1; do L=check/replay-judge$l.log; date > $L; DUMP=$O/dump-replay SLIDE_K=127 CWSR=20930560 REPLAY=$O/check_replay MODINDEX=$PWD/check/index.txt timeout 1100 ./run_judge.sh judge$l $l >> $L 2>&1; echo "rc=$?" >> $L; rm -rf $O/dump-replay; done
