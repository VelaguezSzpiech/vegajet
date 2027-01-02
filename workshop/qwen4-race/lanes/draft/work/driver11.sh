#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
for stage in control11 livecontrol11 prefix11 sim11 livesim11;do
 while [[ ! -s work/$stage.rc ]];do sleep 4; done
 [[ $(<work/$stage.rc) == 0 ]] || exit 3
done
if grep -q 'TIME INVALID' work/{sim11,livesim11}.log;then exit 2;fi
gpuq status |grep -E 'description|purpose|"state"' || true
date
bash work/ab11.sh
date
nice -n19 python3 -B work/score11.py >work/score11.log
