#!/bin/bash
cd /srv/dev/projects/hy41-flash/core/work
MODINDEX=$PWD/check/index.txt timeout 900 ./run_acc.sh acc5_multi 2 > check/replay-acc5.log 2>&1; echo "rc=$?" >> check/replay-acc5.log
