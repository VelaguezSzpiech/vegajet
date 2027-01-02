#!/bin/bash
# every 60 s: below 12 GB free on / (or on the lanes' own drive) all ten lanes are stopped cleanly; files and commits stay. Caps agent logs.
R=/srv/dev/projects/ds41-iq1m; O=$R/main/work/overnight; cd $R; LIM=${LIM:-12}
ALL="flow attn csa experts xdown astra dspark dshead dsdense dsmoe"; n=0
free(){ df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
while :; do
  a=${TEST_FREE:-$(free /)}; b=$(free $R)
  if { [ $a -lt $LIM ] || [ $b -lt $LIM ]; } && [ ! -e $O/PAUSED ]; then
    echo "$(date '+%F %T') free: / $a GB, lanes' drive $b GB, limit $LIM" > $O/PAUSED
    [ -n "$DRY" ] && { echo "would stop: $ALL"; exit; }
    for l in $ALL; do for k in scope service; do systemctl --user stop --no-block ds41-lane-$l.$k 2>/dev/null; done; done
    echo "- $(date '+%H:%M') DISK GUARD stopped all lanes: $(cat $O/PAUSED)" >> OVERNIGHT_REPORT.md
  fi
  if [ $((n++ % 10)) = 0 ]; then # agent logs above 50 MB keep their last 10 MB; only append-mode logs and closed round logs
    for f in */work/lane.out */work/runner.log */work/round[0-9]*.log; do [ -f "$f" ] && [ $(stat -c %s "$f") -gt 52428800 ] || continue
      case $f in *round*) fuser -s "$f" 2>/dev/null && continue;; esac
      tail -c 10485760 "$f" > "$f.cap" && cat "$f.cap" > "$f"; rm -f "$f.cap"; done
  fi
  [ -n "$DRY" ] && { echo "free / $a GB, drive $b GB, no pause needed"; exit; }
  sleep 60; done
