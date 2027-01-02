#!/bin/bash
# latentsrun.sh NAME CARD   weighted latents of the attention core at 64 rows, early and late, one load on one card (0 or 2). ONLY the coordinator starts it. RAS counters before and after.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/split/work; O=/srv/dev-bulk/builds/hy41/split9/l64; n=$1; c=$2
[[ $c =~ ^[02]$ ]] || { echo "card 0 or 2, never 1"; exit 2; }
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
(cd $O && sha256sum -c --quiet SHA256SUMS) || { echo "build changed since the replay"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS | cut -c1-64)" $W/latents/replayl.ok || { echo "this build has no passed replay"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }; rc=0
VJ_LANE=split $R/card.sh -c $c -t 60 -p split-prefill-latents-same -d "Prefill: do the weighted latents run faster in the new kernel, early and late in the text, with the same bits?" $n -- \
  env VJ_VA_SLIDE=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 50 $O/latents_probe $O/mod || rc=$?
b=$(ras); printf '%s\t%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged"; exit $rc
