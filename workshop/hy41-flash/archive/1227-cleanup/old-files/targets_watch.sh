#!/bin/bash
# targets_watch.sh   After every whole-model run: rewrite TARGETS.md, tell the lanes, restart lanes that stopped while parts are open. Ends after 10 hours.
R=/srv/dev/projects/hy41-flash; cd $R; seen=$(grep -c $'\tsynth\t' CARD-LOG.tsv); end=$((SECONDS+36000))
while [ $SECONDS -lt $end ]; do
  n=$(grep -c $'\tsynth\t' CARD-LOG.tsv)
  if [ $n -gt $seen ]; then seen=$n; f=$(grep $'\tsynth\t' CARD-LOG.tsv | tail -1 | cut -f8)
    if python3 -B targets.py $f > .targets.new 2> .targets.err; then mv .targets.new TARGETS.md; m="new full run $(basename $f), TARGETS.md rewritten: $(grep '^## arm' TARGETS.md | cut -c1-60 | tr '\n' ';') still OPEN: $(grep -c OPEN TARGETS.md) lines"; else m="run $(basename $f) gave no 42-layer table: $(cat .targets.err)"; fi
    echo "$(date +%T) $m"; for l in $(cut -d" " -f2 lanes.active); do echo "[targets $(date +%H:%M)] $m" >> $l/work/INBOX.md; done
  fi
  # lanes.active: ENGINE LANE per line, the only lanes that run (owner, 2026-12-25: 3 Astra, 3 DeepSeek, 4 Neon)
  while read -r e l; do [ -n "$l" ] || continue; for x in astra lane neon; do systemctl --user -q is-active hy41-$x-$l && continue 2; done
    s=$(head -1 $l/work/STATUS 2>/dev/null); case "$s" in BLOCKED*) [ "$s" = "$(cat $l/work/.told 2>/dev/null)" ] || { echo "$(date +%T) $l $s"; echo "$s" > $l/work/.told; };; esac
    c=$(cat $l/work/.restarts 2>/dev/null || echo 0); if [ $c -lt 20 ]; then echo $((c+1)) > $l/work/.restarts; ./lane-start.sh $e $l < /dev/null; elif [ $c = 20 ]; then echo 21 > $l/work/.restarts; echo "$(date +%T) $l stopped 20 times, left alone"; fi; done < lanes.active
  sleep 15
done
