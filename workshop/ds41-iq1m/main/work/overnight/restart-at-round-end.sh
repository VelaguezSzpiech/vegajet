#!/bin/bash
# restart-at-round-end.sh LANE: waits until the running round of the lane has ended, then restarts it once with the current pi-lane.sh
R=/srv/dev/projects/ds41-iq1m; O=$R/main/work/overnight; cd $R; l=$1; n=$(wc -l < $l/work/rounds.log); e=$(cat $O/engine.$l 2>/dev/null || echo ds)
for i in $(seq 1440); do [ "$(wc -l < $l/work/rounds.log)" -gt $n ] && break; sleep 10; done
[ "$(wc -l < $l/work/rounds.log)" -gt $n ] || exit 1; [ -e $O/PAUSED ] && exit 0
for k in scope service; do systemctl --user stop ds41-lane-$l.$k 2>/dev/null; done; systemctl --user reset-failed ds41-lane-$l.scope ds41-lane-$l.service 2>/dev/null; rm -f $l/work/STATUS
m=5G; [ $e = neon ] && m=8G
systemd-run --user --collect -q --unit=ds41-lane-$l --setenv=E=$e -p MemoryMax=$m -p MemorySwapMax=0 -p Nice=19 -p StandardOutput=append:$R/$l/work/lane.out -p StandardError=append:$R/$l/work/lane.out $R/pi-lane.sh $l work
echo "$(date +%H:%M) $l restarted as $e" >> $O/restart.log
