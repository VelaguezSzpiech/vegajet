#!/bin/bash
# run_once.sh NAME CARD   ONLY THE COORDINATOR starts this. One load on one card (0 or 2): all expert tiles of a batch in one launch against the approved four. RAS counters before and after.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/decode3/work; O=/srv/dev-bulk/builds/hy41/decode3/once; n=$1; c=$2; l=${3:-3,10,17,20,30}
[[ $c =~ ^[02]$ ]] || { echo "card 0 or 2, never 1"; exit 2; }; [[ $l =~ ^3,10,17,20,30$ ]] || { echo "layers 3,10,17,20,30"; exit 2; }
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
(cd $O && sha256sum -c --quiet SHA256SUMS) || { echo "build changed since the replay"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS | cut -c1-64)" $W/experts64/replay_once.ok || { echo "this build has no passed replay"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }; rc=0
VJ_LANE=decode3 $R/card.sh -c $c -t 90 -p hy41-prefill-once -d "Prefill with 64 rows: do the expert products run faster when all their pieces are done in one go instead of four, with exactly the same results?" $n -- \
  env VJ_VA_SLIDE=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 80 $O/one_probe $O/mod $O/one.bin $O/tiles.txt $l || rc=$?
b=$(ras); printf '%s\t%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged"; exit $rc
