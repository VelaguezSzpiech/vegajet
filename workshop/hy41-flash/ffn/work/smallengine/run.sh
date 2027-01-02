#!/bin/bash
# run.sh NAME   ONLY THE COORDINATOR starts this. Whole model, three cards, one load: 1920 positions, 64 rows, forwards and backwards, pauses of 12 s. Arms exact64, same8, same8small.
# Decides: same8small against same8, at least 30 us a token less in both directions, and every bit of exact64 (last logits both ways, all caches once).
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/ffn/small; O=/srv/dev-bulk/builds/hy41/ffn/engine_small1; n=$1; l=exact64,same8,same8small
[[ $n =~ ^[a-z0-9-]+$ ]] || { echo "name: a-z 0-9 -"; exit 2; }
for f in $R/ffn/work/NO-CARDS $R/decode3/work/NO-CARDS; do [ ! -e $f ] || { cat $f; exit 4; }; done; [ ! -e $R/ffn/work/cards/$n.log ] || { echo "$n exists already"; exit 2; }
python3 -B $W/modcheck.py check $S $O/mod; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $W/checked.ok || { echo "this build has not passed check.sh"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
export BUDGET=160 PAUSE=12 ARMTOK=1920 EXPECT="$(cat $W/forecast.txt)"; . $W/engine_args.sh; mkdir -p $O/dump-$n; engine_args 64 arms $O/dump-$n --arm-list $l; rc=0
VJ_LANE=ffn $R/card.sh -c 0,1,2 -t 180 -p hy41-prefill-small-engine -d "Prefill on the whole model, 1920 prompt tokens, 64 at once: do four small steps in a faster form save time with exactly the same results?" $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $R/ffn/work/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $R/ffn/work/NO-CARDS; exit 9; }
echo "RAS unchanged, rc=$rc"; python3 -I $W/verdict.py $R/ffn/work/cards/$n.log; exit $rc
