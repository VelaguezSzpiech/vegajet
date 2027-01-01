#!/bin/sh
# Runs Neon round after round until STATUS says it is finished.
# Safe to run again after a reboot.
B=/srv/dev-bulk/builds/m5n; W=$B/neon220/work
[ -d $B/neon220/src ] || git -C /srv/dev/projects/vegajet-m5n worktree add -q $B/neon220/src -b m5n/neon-raw m5n/engine || exit 1
fast=0; i=0
while [ $i -lt 20 ]; do
  i=$((i+1)); t0=$(date +%s); rm -f $W/STATUS
  cd $W && env HOME=$HOME $HOME/.local/bin/agy -p "$(cat $W/prompt.txt)" --model gemini-4-neon-xhigh --mode auto --no-server \
    --add-dir $B --add-dir /srv/dev-bulk/vj-ds41-swarm/math_engine > $W/round$i.log 2>&1
  rc=$?; dt=$(( $(date +%s) - t0 )); st=$(head -1 $W/STATUS 2>/dev/null)
  echo "round $i rc=$rc ${dt}s ${st}" >> $W/rounds.log
  case "$st" in ACHIEVED*|IMPOSSIBLE*|BLOCKED*) break;; esac
  if [ $dt -lt 180 ]; then fast=$((fast+1)); else fast=0; fi
  [ $fast -ge 3 ] && { echo "BLOCKED neon exits immediately, see round$i.log" > $W/STATUS; break; }
done
cat $W/rounds.log; tail -40 $W/round$i.log
