#!/bin/bash
# quiet.sh   Freezes OUR CPU jobs (hy41.slice: light.sh, sim.sh, heavy.sh) while a speed run measures, at most 150 s per run (agreed with the DeepSeek team 2026-12-25).
# Theirs: /srv/dev-bulk/irongate/MEASURING, older than 150 s = ignored. Ours: a run of card.sh whose weights are loaded; then MEASURING-HY41 is written for them.
# Never agents, shells or programs that hold the cards (they are not in the slice). File QUIET_OFF switches it off. Ends: everything goes on, our file is removed.
R=/srv/dev/projects/hy41-flash; D=/srv/dev-bulk/irongate; F=$D/MEASURING-HY41; on=0; since=0; own=
go() { systemctl --user thaw hy41.slice 2>/dev/null; on=0; }
trap 'go; rm -f $F' EXIT; trap 'exit 0' TERM INT
go
while :; do
  now=$(date +%s); run=
  for s in $R/*/work/cards/*.log.start; do l=${s%.start}; [ -e "$s" ] && [ $((now-$(stat -c %Y "$s" 2>/dev/null || echo 0))) -lt 200 ] && grep -q '^loaded .* GiB' "$l" 2>/dev/null && ! grep -q '^cards idle, queues' "$l" && run=$l; done
  if [ -n "$run" ]; then [ "$run" = "$own" ] || { own=$run; basename "$run" .log > $F; }; else [ -n "$own" ] && rm -f $F; own=; fi
  want=0; t=0; load=0
  # 2026-12-26: also while a run of ours loads its weights (climb21 did not finish loading beside our own builds). Freezes only OUR jobs, nothing is asked of the others.
  for s in $R/*/work/cards/*.log.start; do l=${s%.start}; [ -e "$s" ] && [ $((now-$(stat -c %Y "$s" 2>/dev/null || echo 0))) -lt 175 ] && grep -aq '^START address' "$l" 2>/dev/null && ! grep -aq '^loaded .* GiB\|^cards idle, queues\|stop signal' "$l" && want=1 load=1; done
  [ -n "$own" ] && [ -e $F ] && t=$(stat -c %Y $F 2>/dev/null || echo 0) && [ $((now-t)) -lt 150 ] && want=1
  [ -e $D/MEASURING ] && t=$(stat -c %Y $D/MEASURING 2>/dev/null) && [ -n "$t" ] && [ $((now-t)) -lt 150 ] && want=1
  [ -e $R/QUIET_OFF ] && want=0
  # several runs back to back must not stop our work for good: at most 300 s frozen, then 60 s of work
  # (never in the middle of loading, which ends after 175 s at the latest)
  if [ $load = 0 ]; then if [ $on = 1 ] && [ $((now-since)) -ge 300 ]; then want=0; rest=$((now+60)); fi; [ $now -lt ${rest:-0} ] && want=0; fi
  if [ $want = 1 ] && [ $on = 0 ]; then systemctl --user freeze hy41.slice && on=1 since=$now && echo "$(date +%T) quiet: ${own:-DeepSeek}"
  elif [ $want = 0 ] && [ $on = 1 ]; then go; echo "$(date +%T) going on"; fi
  sleep 1
done
