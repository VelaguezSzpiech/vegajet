#!/bin/bash
# run_engine.sh NAME [ROWS]   whole prefill on three cards: whole matrices and the split in one job, accuracy case, timed case, decode step. RAS before and after.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/pq2/work; O=/srv/dev-bulk/builds/hy41/pq2/engine; NAME=$1; N=${2:-128}; . $W/engine_args.sh; D=$O/dump-$NAME
[[ $N =~ ^(96|128)$ ]] || { echo "rows 96 or 128"; exit 2; }; [ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
(cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed since the replay"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }; rc=0; mkdir -p $D; engine_args $N both $D
VJ_LANE=pq2 $R/card.sh -c 0,1,2 -t 180 -p pq2-split -d "Prefill: reads a long prompt with whole matrices and with matrices split over the three cards, compares speed and checks the answers" $NAME -- \
  $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $NAME $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $NAME" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged"
[ $rc = 0 ] && { taskset -c 0-8 python3 -B $W/tools/compare_ways.py $D /srv/dev-bulk/builds/hy41/core/dump-first12 > $W/cards/$NAME-compare.log || rc=5; tail -1 $W/cards/$NAME-compare.log; }
grep -h "^MEASURED" $W/cards/$NAME.log || true; exit $rc
