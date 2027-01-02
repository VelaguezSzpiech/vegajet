#!/bin/bash
# attendengine.sh NAME   ONLY THE COORDINATOR starts this. Whole model, three cards, one load, 1920 tokens: exact64, same8 and attend (way 22) in turns, forwards then backwards; every bit against exact64.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/split/work; O=/srv/dev-bulk/builds/hy41/split9/ae; n=$1
[ ! -e $W/NO-CARDS ] || { cat $W/NO-CARDS; exit 4; }; [ ! -e $W/cards/$n.log ] || { echo "$n exists already"; exit 2; }
(cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $W/attend/ready22.ok || { echo "this build has not passed checkw.sh"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }; rc=0
export STATE=$W/attend/state22 DEC=$W/attend/state22/dec BUDGET=160 PAUSE=12 ARMTOK=1920 EXPECT="work on the cards about 30 s (1920 tokens six times), pauses about 60 s, loading before that about 30 s"; mkdir -p $STATE $O/dump-$n; . $W/attend/engine_args22.sh; engine_args 64 arms $O/dump-$n --arm-list exact64,same8,attend
VJ_LANE=split $R/card.sh -c 0,1,2 -t 180 -p split-prefill-attend-engine -d "Hy4.1 reading a prompt of 1920 tokens: is the new attention core faster in the whole model, with every bit of today?" $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged, rc=$rc"; exit $rc
