#!/bin/bash
# replay of load 2 with the slide, k = $1
cd /srv/dev/projects/hy41-flash/core/work; L=check/replay-slide$1${2:-}.log; date > $L
SLIDE_K=$1 CWSR=20930560 REPLAY=/srv/dev-bulk/builds/hy41/core/check_replay MODINDEX=$PWD/check/index.txt timeout 900 ./run_acc.sh acc6_multi 2 >> $L 2>&1; echo "rc=$?" >> $L
