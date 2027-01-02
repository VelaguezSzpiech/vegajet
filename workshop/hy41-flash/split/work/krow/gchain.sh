#!/bin/bash
# gchain.sh   after a running replay: engine of the merged commit, both replays (lists compared; host times), code pack test of both lists
cd /srv/dev/projects/hy41-flash/split/work/krow; B=/srv/dev-bulk/builds/hy41/split9
while pgrep -f "^$B/engg/replay " >/dev/null; do sleep 2; done; cp replay-g-127-0.log replay-g-before-merge.log
./gbuild.sh || exit 1
./replay-g.sh 127 1 > /dev/null; tail -n 1 replay-g-127-1.log
./replay-g.sh 127 0 > /dev/null; tail -n 1 replay-g-127-0.log
cd $B/wk; for l in sp attn; do echo "== $l"; /srv/dev/projects/hy41-flash/sim.sh timeout 1500 python3 -B tests/test_hy41_code_pack.py $B/engg/chk/pack/cp $B/engg/mod $B/engg/pack-krow-$l.txt $B/engg/chk/pack | tail -n 1; done; echo DONE
