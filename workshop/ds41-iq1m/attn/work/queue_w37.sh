#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/attn
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 41 ]; do sleep 5; done
B=/srv/dev/projects/ds41-iq1m/main/work/step/ov_26c75802
O=/srv/dev/projects/ds41-iq1m/attn/work/step/v12a
A="VJ_IQ_SWEEP_REPS=41"
setsid nohup ./work/whole_run.sh $O w37-ours16 16 $A > work/w37-ours16.out 2>&1 & sleep 2
setsid nohup ./work/whole_run.sh $B w37-base1200 1200 $A > work/w37-base1200.out 2>&1 & sleep 2
setsid nohup ./work/whole_run.sh $O w37-ours1200 1200 $A > work/w37-ours1200.out 2>&1 & sleep 2
setsid nohup ./work/whole_run.sh $O w37-ours16-exact 16 VJ_IQ_EXACT=1 > work/w37-ours16-exact.out 2>&1 & sleep 2
setsid nohup ./work/whole_run.sh $O w37-ours1200-exact 1200 VJ_IQ_EXACT=1 > work/w37-ours1200-exact.out 2>&1 & sleep 2
