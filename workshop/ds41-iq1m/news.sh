#!/bin/bash
# news.sh LANE: prints what was added to COMMON.md and to the lane's INBOX.md since it was last shown.
# Nothing is marked as shown when the output goes to /dev/null.
[ "$(readlink /proc/$$/fd/1)" = /dev/null ] && exit 0
R=/srv/dev/projects/ds41-iq1m; W=$R/$1/work; for f in $R/COMMON.md $W/INBOX.md; do s=$W/.seen-$(basename $f); n=$(wc -c < $f); o=$(cat $s 2>/dev/null); o=${o:-$n}; [ $n -gt $o ] && { echo; echo "=== NEW IN $f, READ AND APPLY NOW ==="; tail -c +$((o+1)) $f | head -c 12000; }; echo $n > $s; done; exit 0
