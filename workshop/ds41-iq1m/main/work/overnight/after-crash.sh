#!/bin/bash
# After the crash of 2026-12-25 01:02: agent-reboot resumed the four Neon rounds. Start each lane's loop when its resumed round has ended, then run loop.sh.
R=/srv/dev/projects/ds41-iq1m; cd $R; O=$R/main/work/overnight; todo="flow onelayer accept prefill2"
busy(){ local p; for p in $(pgrep -f 'antigravity/agy|pi-lane.sh'); do [ "$(readlink -f /proc/$p/cwd)" = "$(readlink -f $R/$1/work)" ] && return 0; done; return 1; }
while [ -n "$todo" ]; do rest=
 for l in $todo; do if busy $l; then rest="$rest $l"; else rm -f $l/work/STATUS; echo "$(date +%T) start $l"
  E=neon setsid systemd-run --user --scope --collect -q --unit=ds41-lane-$l -p MemoryMax=8G -p MemorySwapMax=0 nice -n 19 ./pi-lane.sh $l work >> $l/work/lane.out 2>&1 < /dev/null & fi; done
 todo=$rest; [ -z "$todo" ] || sleep 20; done
sleep 30; exec bash $O/loop.sh
