#!/bin/bash
# run_wen.sh NAME [LIST]   ONLY THE COORDINATOR starts this. Whole model, three cards, one load: 1920 positions, 64 rows, forwards and backwards, pauses of 12 s. LIST: exact64,wide,fullwide (at most 3 arms).
# Decides: wide against exact64 (same bits: last logits both ways, all caches once; at least 100 us a token less both ways). fullwide has no partner in this list: a speed, unjudged.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/decode3/w-wen; O=/srv/dev-bulk/builds/hy41/decode3/engine_wide1; n=$1; l=${2:-exact64,wide,fullwide}
[[ $n =~ ^[a-z0-9-]+$ ]] || { echo "name: a-z 0-9 -"; exit 2; }; [[ $l =~ ^(exact64,wide,fullwide|exact64,wide)$ ]] || { echo "exact64,wide,fullwide or exact64,wide"; exit 2; }
for f in $W/NO-CARDS $R/decode3/work/NO-CARDS; do [ ! -e $f ] || { cat $f; exit 4; }; done; [ ! -e $R/decode3/work/cards/$n.log ] || { echo "$n exists already"; exit 2; }
python3 -B $W/modcheck.py check $S $O/mod; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $W/checked.ok || { echo "this build has not passed check_wen.sh"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
export BUDGET=160 PAUSE=12 ARMTOK=1920 EXPECT="$(cat $W/forecast.txt)"; . $W/engine_args.sh; mkdir -p $O/dump-$n; engine_args 64 arms $O/dump-$n --arm-list $l; rc=0
VJ_LANE=decode3 $R/card.sh -c 0,1,2 -t 180 -p hy41-prefill-wide-engine -d "Prefill on the whole model, 1920 prompt tokens, 64 at once: does reading the expert inputs in wider pieces save time with exactly the same results?" $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $R/decode3/work/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged, rc=$rc"; python3 -I $W/verdict.py $R/decode3/work/cards/$n.log; exit $rc
