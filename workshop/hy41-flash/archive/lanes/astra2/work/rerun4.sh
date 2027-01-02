#!/bin/bash
set -eu
export ROOT=/srv/dev-bulk/builds/hy41/astra2/d6476e8ccf61 OPENBLAS_NUM_THREADS=1
if [ "$1" = locked ]; then
 shift
 PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card,sys;sys.exit(75 if card.cards_busy() else 0)'
 if [ "$1" = early ]; then exec bash gate-replay.sh --summary "$ROOT/early.json" 4 6 12 28 32; fi
 exec bash replay.sh "$1"
fi
for i in {1..900}; do [ -s "$ROOT/base/results.json" ] && break; sleep 1; done
test -s "$ROOT/base/results.json"
for v; do
 while :; do
  PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card; card.wait_for_cards()'
  if ../../heavy.sh bash rerun4.sh locked "$v" >>"r4-$v.log" 2>&1; then echo "$(date +%T) $v $(tail -1 "r4-$v.log")"; break; else rc=$?; fi
  if [[ $rc != 75 ]]; then echo "$v replay failed $rc"; break; fi
 done
done
