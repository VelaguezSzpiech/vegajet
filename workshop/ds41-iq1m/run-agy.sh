#!/bin/sh
# run-agy.sh LANE: rounds LAUNCHER: Neon through agy while Astra is out of quota. No permission-skipping flags.
R=/srv/dev/projects/ds41-iq1m; L=$1; A=${2:-agy}; case "$A" in agy|agy-plain|agy1) ;; *) exit 2;; esac; case "$L" in flow|attn|experts|astra) ;; *) exit 2;; esac
W=$R/$L/work; cd "$W" || exit 1; fast=0; i=$(ls round*.log 2>/dev/null | wc -l); end=$((i+12))
while [ $i -lt $end ]; do i=$((i+1)); t0=$(date +%s); rm -f STATUS
  env HOME=$HOME $HOME/.local/bin/$A -p "$(cat prompt.txt)" --model gemini-4-neon-high --mode auto --no-server \
    --add-dir $R --add-dir /srv/dev/projects/strata-ref --add-dir /srv/dev-bulk/vj-ds41-swarm/math_engine_workers > round$i.log 2>&1; rc=$?
  dt=$(( $(date +%s)-t0 )); echo "round $i agy rc=$rc ${dt}s $(head -1 STATUS 2>/dev/null)" >> rounds.log
  grep -q "no output produced" round$i.log && { echo "BLOCKED a tool was refused, see round$i.log" > STATUS; break; }
  case "$(head -1 STATUS 2>/dev/null)" in DONE*|BLOCKED*) break;; esac
  [ $dt -lt 120 ] && fast=$((fast+1)) || fast=0; [ $fast -ge 2 ] && { echo "BLOCKED exits immediately, see round$i.log" > STATUS; break; }
done; tail -8 rounds.log; tail -40 round$i.log
