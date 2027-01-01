#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1
if [ "$1" = locked ]; then
 shift
 PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card,sys;sys.exit(75 if card.cards_busy() else 0)'
 exec python3 -B c4score.py "$1"
fi
ready=()
for v; do
 if ../../light.sh bash c4build.sh "$v" >"$v.log" 2>&1; then ready+=("$v"); else echo "$v gate FAIL"; fi
done
for v in "${ready[@]}"; do
 while :; do
  PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card; card.wait_for_cards()'
  if ../../heavy.sh bash c4batch.sh locked "$v" >>"$v.log" 2>&1; then echo "$(date +%T) $v $(tail -1 "$v.log")"; break; else rc=$?; fi
  if [[ $rc != 75 ]]; then echo "$v replay failed $rc"; break; fi
 done
done
