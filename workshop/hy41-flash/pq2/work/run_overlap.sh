#!/bin/bash
# run_overlap.sh NAME          Overlap probe on three cards, one job of three programs: 96 rows x 1 round, 96 x 20, 128 x 20. The first failure or change of a RAS counter ends the job.
# run_overlap.sh --test [fail|ras]   the same job on the CPU (--dry). fail: the first program fails. ras: a wrong value from before the job. The later programs must not start.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/pq2/work; O=/srv/dev-bulk/builds/hy41/pq2; P=$O/hy41_prefill_overlap
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
if [ "$1" = --job ]; then   # inside the reservation: --job RAS_BEFORE [--dry [fail]]
  before=$2; dry=${3:-}; n=0
  for x in "96 1" "96 20" "128 20"; do
    n=$((n+1)); set -- $x; [ $n = 1 ] || sleep 10
    echo "== program $n: $1 rows, $2 rounds, $(date +%T)"
    if [ $n = 1 ] && [ "${VJ_TEST_FAIL:-}" = 1 ] && [ -n "$dry" ]; then timeout 25 false; else timeout 25 $P --mod $O/mod --rows $1 --rounds $2 $dry; fi
    now=$(ras); [ "$now" = "$before" ] || { echo "RAS counters changed after program $n: $now"; exit 9; }
    echo "== program $n ended, RAS unchanged"
  done
  echo "== all three programs done"; exit 0
fi
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
(cd $O && sha256sum -c --quiet SHA256SUMS) || { echo "build changed since the proof"; exit 3; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
if [ "$1" = --test ]; then [ "${2:-}" = ras ] && a="$a wrong"; [ "${2:-}" = fail ] && export VJ_TEST_FAIL=1; exec "$W/run_overlap.sh" --job "$a" --dry; fi
NAME=$1; rc=0
VJ_LANE=pq2 $R/card.sh -c 0,1,2 -t 120 -p pq2-overlap -d "Prefill on three cards: does sending one half batch cost no extra time beside the matrix product of the other half?" $NAME -- \
  env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $W/run_overlap.sh --job "$a" || rc=$?
b=$(ras); printf '%s\t%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $NAME $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $NAME" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged"; exit $rc
