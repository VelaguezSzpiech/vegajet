#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1
if [ "$1" = locked ]; then
 shift
 PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card,sys;sys.exit(75 if card.cards_busy() else 0)'
 exec python3 -B g5score.py "$@"
fi
mode=$1;shift
for i in {1..300}; do grep -q "^$mode " build5.log && break; sleep 1; done
grep -q "^$mode 0$" build5.log || exit 2
for p; do
 while :; do
  PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card; card.wait_for_cards()'
  if ../../heavy.sh bash g5batch.sh locked "$mode" "$p" >>"g5-$mode-$p.log" 2>&1; then echo "$(date +%T) $mode $p $(tail -1 "g5-$mode-$p.log")"; break; else rc=$?; fi
  if [[ $rc != 75 ]]; then echo "$mode $p replay failed $rc"; exit "$rc"; fi
 done
done
