#!/bin/bash
# stop-at-round-end.sh LANE [MINUTES]: stops the lane for good when its running round has ended, at the latest after MINUTES (default 10). Files and separate card services stay.
R=/srv/dev/projects/ds41-iq1m; O=$R/main/work/overnight; cd $R; l=$1; n=$(wc -l < $l/work/rounds.log); end=$(($(date +%s)+${2:-10}*60)); why=deadline
while [ $(date +%s) -lt $end ]; do [ "$(wc -l < $l/work/rounds.log)" -gt $n ] && { why=round-end; break; }; sleep 3; done
for k in scope service; do systemctl --user stop ds41-lane-$l.$k 2>/dev/null; done; systemctl --user reset-failed ds41-lane-$l.scope ds41-lane-$l.service 2>/dev/null
rm -f $O/rl.$l $O/dead.$l $O/qw.$l $O/blk.$l; echo "RETIRED by order of the user, 12-25" > $l/work/STATUS
echo "$(date +%H:%M) $l retired ($why), uncommitted files: $(git -C $l/src status --short | grep -vc '^??')" >> $O/restart.log
