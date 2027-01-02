#!/bin/bash
# Wakes the coordinator when a deciding run has finished or staging has a new merge. Args: run names (as in CARD-LOG.tsv, prefixes)
cd /srv/dev/projects/ds41-iq1m; h=$(git -C main/work/staging rev-parse HEAD); n=$(wc -l < CARD-LOG.tsv); p=$(IFS='|'; echo "$*")
while sleep 20; do
  r=$(tail -n +$((n+1)) CARD-LOG.tsv | awk -F'\t' -v p="^($p)" '$3~p && $5!~/cancelled|queue/{print $2,$3,$5,$NF}'); m=
  [ "$(git -C main/work/staging rev-parse HEAD)" = "$h" ] || m=$(git -C main/work/staging log --oneline $h..HEAD | cut -c1-120)
  [ -n "$r$m" ] && break; done
date +%H:%M; [ -n "$m" ] && echo "NEW IN STAGING: $m"
echo "$r" | while read -r l name rc f; do [ -n "$name" ] || continue; echo "## $l $name $rc"; grep -aE 'SPREAD m=[16] |EXACT|FAIL|comparison|ARM|HOLDER|SPEC.*tok/s|parity|PASS' $f | grep -avE 'manifest|"waiting"' | tail -14 | cut -c1-230; done
