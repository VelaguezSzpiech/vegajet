#!/bin/bash
# run_gemm2.sh NAME CARD [ROWS...]   two rows per lane against the base, one card (0 or 2), one job. RAS before and after.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/pq2/work; O=/srv/dev-bulk/builds/hy41/pq2; NAME=$1; CARD=$2; shift 2; [ $# -gt 0 ] || set -- 96 128
[[ $CARD =~ ^[02]$ ]] || { echo "card 0 or 2"; exit 2; }; for n in "$@"; do [[ $n =~ ^(96|128)$ ]] || { echo "rows 96 or 128"; exit 2; }; done
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
(cd $O && sha256sum -c --quiet SHA256SUMS.gemm2) || { echo "build changed since the proof"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }; rc=0
VJ_LANE=pq2 $R/card.sh -c $CARD -t 60 -p pq2-two-rows -d "Prefill: are the large matrix products faster when every loaded value is used for two rows at once?" $NAME -- timeout 50 $O/gemm2_probe $O/mod "$@" || rc=$?
b=$(ras); printf '%s\t%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $NAME $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $NAME" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged"; exit $rc
