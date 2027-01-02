#!/bin/bash
# run_wide.sh NAME CARD [LAYERS]   ONLY THE COORDINATOR starts this. One load on one card (0 or 2): experts with wide reads of x against today's kernels. RAS counters before and after.
# LAYERS: 20,30 as ordered (only IQ3_S up has a new form there) or 3,10,17,20,30 (all four formats, up and down).
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/decode3/work; O=/srv/dev-bulk/builds/hy41/decode3/wide; n=$1; c=$2; l=${3:-20,30}
[[ $c =~ ^[02]$ ]] || { echo "card 0 or 2, never 1"; exit 2; }; [[ $l =~ ^(20,30|3,10,17,20,30)$ ]] || { echo "layers 20,30 or 3,10,17,20,30"; exit 2; }
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
(cd $O && sha256sum -c --quiet SHA256SUMS) || { echo "build changed since the replay"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS | cut -c1-64)" $W/experts64/replay_wide.ok || { echo "this build has no passed replay"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }; rc=0
VJ_LANE=decode3 $R/card.sh -c $c -t 90 -p hy41-prefill-wide -d "Prefill with 64 rows: do the expert products run faster when the inputs are read in wider pieces, with exactly the same results?" $n -- \
  env VJ_VA_SLIDE=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 80 $O/wide_probe $O/mod $O/wide.bin $O/tiles.txt $l || rc=$?
b=$(ras); printf '%s\t%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged"; exit $rc
