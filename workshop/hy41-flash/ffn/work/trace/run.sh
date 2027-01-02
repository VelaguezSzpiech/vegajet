#!/bin/bash
# run.sh NAME WAY   ONLY THE COORDINATOR starts this. WAY: attsmall or bundle, the fastest approved one. Whole model, three cards, one load, NO SPEED CLAIM: 64 rows, 1920 positions three times (plain, stamped, plain) with rests of 12 s, stamps only at positions 0 to 383 and 1536 to 1919.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/ffn/trace; O=/srv/dev-bulk/builds/hy41/ffn/engine_trace2; n=$1; export WAY=${2:?way} PAUSE=12 BUDGET=160
[[ $WAY = attsmall || $WAY = bundle ]] || { echo "way: attsmall or bundle"; exit 2; }; [[ $n =~ ^[a-z0-9-]+$ ]] || { echo "name: a-z 0-9 -"; exit 2; }
for f in $R/ffn/work/NO-CARDS $R/decode3/work/NO-CARDS; do [ ! -e $f ] || { cat $f; exit 4; }; done; [ ! -e $R/ffn/work/cards/$n.log ] || { echo "$n exists already"; exit 2; }
$W/basecheck.sh || { echo "merge the new way 26 and build again before the trace"; exit 3; }
python3 -B $W/modcheck.py check $S $O/mod; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $W/checked.ok || { echo "this build has not passed check.sh"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
. $W/engine_args.sh; mkdir -p $O/dump-$n; engine_args ${ROWS:-64} trace $O/dump-$n; rc=0
VJ_LANE=ffn $R/card.sh -c 0,1,2 -t 180 -m trace -d "Prefill on the whole model with time stamps behind every step: where does the time of a batch go, and which card waits for which? No speed claim." $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $R/ffn/work/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $R/ffn/work/NO-CARDS; exit 9; }
echo "RAS unchanged, rc=$rc"; [ $rc != 0 ] || python3 -B $W/sheet.py $O/dump-$n/trace.txt $W/lists/$WAY.txt --old /srv/dev-bulk/builds/hy41/decode3/engine_trace1/dump-trace64a/trace.txt $R/decode3/work/trace/dry/trace.txt | tee $W/$n.sheet; exit $rc
