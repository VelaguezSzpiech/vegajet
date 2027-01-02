#!/bin/sh
# Usage: gq.sh CARDS PURPOSE MAXSEC OUTLOG -- cmd...
set -u
cards=$1; purpose=$2; maxsec=$3; outlog=$4; shift 4
[ "${1:-}" = "--" ] && shift
errlog="${outlog}.gq.err"
for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
  /usr/local/bin/gpuq run --cards "$cards" --wait 1500 --max-sec "$maxsec" --stop-on-disconnect --purpose "$purpose" -- "$@" > "$outlog" 2> "$errlog"
  rc=$?
  if [ $rc -ne 0 ] && grep -qE 'not drained|no grant|VRAM not drained' "$errlog"; then
    sleep 12
    continue
  fi
  break
done
echo "gq purpose=$purpose cards=$cards rc=$rc tries=$i"
tail -n 10 "$errlog"
exit $rc
