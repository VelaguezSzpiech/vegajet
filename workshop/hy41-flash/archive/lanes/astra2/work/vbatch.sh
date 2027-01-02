#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 ROOT=/srv/dev-bulk/builds/hy41/astra2/d6476e8ccf61
if [ "$1" = locked ]; then
 shift; v=$1
 PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card,sys;sys.exit(75 if card.cards_busy() else 0)'
 mkdir -p "$ROOT/$v"
 cp "$ROOT/../$v/vj_hy41_trips.hsaco" "$ROOT/$v/"
 bash replay.sh "$v" >&2 && exec python3 -B vscore.py "$v"
 exit 1
fi
donebuild=()
for v; do
 if ../../light.sh bash vbuild.sh "$v" >"$v.log" 2>&1; then donebuild+=("$v"); else echo "$v gate FAIL"; fi
done
for v in "${donebuild[@]}"; do
 while :; do
  PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card; card.wait_for_cards()'
  if ../../heavy.sh bash vbatch.sh locked "$v" >>"$v.log" 2>&1; then echo "$(date +%T) $v $(tail -1 "$v.log")"; break; else rc=$?; fi
  if [[ $rc != 75 ]]; then echo "$v replay failed $rc"; break; fi
 done
done
