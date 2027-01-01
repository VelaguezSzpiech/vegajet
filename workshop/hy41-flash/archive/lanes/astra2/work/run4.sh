#!/bin/bash
set -eu
ROOT=/srv/dev-bulk/builds/hy41/astra2/d6476e8ccf61
export OPENBLAS_NUM_THREADS=1
for i in {1..1200}; do test -s "$ROOT/early.json" && break; sleep 1; done
test -s "$ROOT/early.json"
if [ "$1" != c4-base ]; then for i in {1..900}; do test -s "$ROOT/core32.json" && break; sleep 1; done; fi
for v; do
 while :; do
  PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card; card.wait_for_cards()'
  if ../../heavy.sh bash c4batch.sh locked "$v" >>"$v.log" 2>&1; then echo "$(date +%T) $v $(tail -1 "$v.log")"; break; else rc=$?; fi
  if [[ $rc != 75 ]]; then echo "$v replay failed $rc"; if [ "$v" = c4-base ]; then exit "$rc"; fi; break; fi
 done
done
