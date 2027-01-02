#!/bin/bash
# headsrun.sh NAME CARD   q_b, k_b, v_b and routed_up at 64 rows, one load on one card (0 or 2). ONLY the coordinator starts it. RAS counters before and after.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/split/work; O=/srv/dev-bulk/builds/hy41/split9/h64; n=$1; c=$2
[[ $c =~ ^[02]$ ]] || { echo "card 0 or 2, never 1"; exit 2; }
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
(cd $O && sha256sum -c --quiet SHA256SUMS) || { echo "build changed since the replay"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS | cut -c1-64)" $W/prefill128/replayh.ok || { echo "this build has no passed replay"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }; rc=0
VJ_LANE=split $R/card.sh -c $c -t 60 -p split-prefill-heads64 -d "Prefill: do four matrix products of the attention and experts run faster in the new kernel, with 64 rows at a time?" $n -- \
  env VJ_VA_SLIDE=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 50 $O/heads_probe $O/mod $O/heads.bin || rc=$?
b=$(ras); printf '%s\t%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged"; exit $rc
