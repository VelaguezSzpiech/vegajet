#!/bin/bash
# all26.sh   dry runs, planted mistakes, replays, check
cd /srv/dev/projects/hy41-flash/split/work/bundle
ARMTOK=1920 DRY=$'64 arms --arm-list exact64,attsmall,bundle\n64 ends --bundle\n64 ends --attsmall\n64 speed --bundle\n64 speed --attsmall' ./engine26.sh dry > dry26.log 2>&1
[ "$(grep -c '^DRY PASS' dry26.log)" = 5 ] || { echo "DRY BAD"; exit 1; }; echo "dry good"
./plant26.sh > plant26-build.log 2>&1; tail -1 plant26.log; ./replays26.sh > replays26.log 2>&1; ./checkw26.sh
