#!/bin/bash
# neon-start.sh LANE...: Neon lanes as scopes of the calling shell. A user service lacks the AppArmor profile that agy's --mode auto needs.
cd /srv/dev/projects/ds41-iq1m
for l in "$@"; do systemctl --user is-active -q ds41-lane-$l.service ds41-lane-$l.scope && { echo "$l already runs"; continue; }
  E=neon setsid systemd-run --user --scope --collect -q --unit=ds41-lane-$l -p MemoryMax=6G -p MemorySwapMax=0 nice -n 19 ./pi-lane.sh $l work >> $l/work/lane.out 2>&1 < /dev/null & sleep 2; done
sleep 15; for l in "$@"; do echo "$l $(systemctl --user is-active ds41-lane-$l.scope) $(ls -t $l/work/round*.log | grep -v rounds | head -1): $(head -c 200 $(ls -t $l/work/round[0-9]*.log | head -1))"; done
