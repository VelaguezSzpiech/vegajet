#!/bin/bash
# waits for the DeepSeek quota, then starts the three DeepSeek lanes again
R=/srv/dev/projects/ds41-iq1m; while [ $(date +%s) -lt $(cat $R/main/work/overnight/ds-quota-until) ]; do sleep 20; done; sleep 30
for l in dsdense dsmoe dspark; do systemctl --user is-active -q ds41-lane-$l && continue; rm -f $R/$l/work/STATUS
systemd-run --user --collect -q --unit=ds41-lane-$l --setenv=E=ds -p MemoryMax=5G -p MemorySwapMax=0 -p Nice=19 -p StandardOutput=append:$R/$l/work/lane.out -p StandardError=append:$R/$l/work/lane.out $R/pi-lane.sh $l work; sleep 5; done
sleep 60; systemctl --user list-units 'ds41-lane-*' --no-legend
