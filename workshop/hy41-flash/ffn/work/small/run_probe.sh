#!/bin/bash
# run_probe.sh NAME CARD   ONLY THE COORDINATOR starts this. One load on one card (0 or 2): query norm, index store, top 16, plan of 12 real batches, today's kernels against the small ones. RAS counters before and after.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/ffn/work/small; O=/srv/dev-bulk/builds/hy41/ffn/smallw/probe; n=$1; c=$2
[[ $n =~ ^[a-z0-9-]+$ ]] || { echo "name: a-z 0-9 -"; exit 2; }; [[ $c =~ ^[02]$ ]] || { echo "card 0 or 2, never 1"; exit 2; }
for f in $R/ffn/work/NO-CARDS $R/decode3/work/NO-CARDS; do [ ! -e $f ] || { cat $f; exit 4; }; done; [ ! -e $R/ffn/work/cards/$n.log ] || { echo "$n exists already"; exit 2; }
(cd $O && sha256sum -c --quiet SHA256SUMS) || { echo "build changed since the replay"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS | cut -c1-64)" $W/probe.ok || { echo "this build has no passed replay"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }; rc=0
VJ_LANE=ffn $R/card.sh -c $c -t 90 -p hy41-prefill-small -d "Prefill with 64 rows: do four small steps that mostly wait run several times faster in a new form, with exactly the same results?" $n -- \
  env VJ_VA_SLIDE=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 80 $O/small_probe $O/mod $O/small.bin || rc=$?
b=$(ras); printf '%s\t%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $R/ffn/work/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $R/ffn/work/NO-CARDS; exit 9; }
echo "RAS unchanged"; exit $rc
