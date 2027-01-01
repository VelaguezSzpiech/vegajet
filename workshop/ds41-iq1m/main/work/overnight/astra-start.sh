#!/bin/bash
# astra-start.sh LANE: starts (or restarts) an Astra lane as a user service
R=/srv/dev/projects/ds41-iq1m; systemctl --user stop ds41-lane-$1.service 2>/dev/null; systemctl --user reset-failed ds41-lane-$1.service 2>/dev/null; rm -f $R/$1/work/STATUS
systemd-run --user --collect -q --unit=ds41-lane-$1 --setenv=E=astra -p MemoryMax=5G -p MemorySwapMax=0 -p Nice=19 -p StandardOutput=append:$R/$1/work/lane.out -p StandardError=append:$R/$1/work/lane.out $R/pi-lane.sh $1 work; echo "$1 $(systemctl --user is-active ds41-lane-$1.service)"
