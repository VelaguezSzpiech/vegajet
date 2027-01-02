#!/bin/bash
# run_trace.sh NAME   ONLY THE COORDINATOR starts this. Whole model, three cards, one load, NO SPEED CLAIM: fullwide, 64 rows, 1920 positions three times (plain, stamped, plain), stamps only at positions 0 to 383 and 1536 to 1919. About 14 s of work behind the load.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/decode3/w-wen; O=/srv/dev-bulk/builds/hy41/decode3/engine_trace1; n=$1
[[ $n =~ ^[a-z0-9-]+$ ]] || { echo "name: a-z 0-9 -"; exit 2; }
for f in $W/NO-CARDS $R/decode3/work/NO-CARDS; do [ ! -e $f ] || { cat $f; exit 4; }; done; [ ! -e $R/decode3/work/cards/$n.log ] || { echo "$n exists already"; exit 2; }
python3 -B $W/modcheck.py check $S $O/mod; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $W/checked.ok || { echo "this build has not passed check_trace.sh"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
. $W/engine_args.sh; mkdir -p $O/dump-$n; engine_args 64 trace $O/dump-$n; rc=0
VJ_LANE=decode3 $R/card.sh -c 0,1,2 -t 120 -m trace -d "Prefill on the whole model with time stamps behind every step: where does the time of a batch go, and which card waits for which? No speed claim." $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $R/decode3/work/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged, rc=$rc"; [ $rc != 0 ] || python3 -B $W/sheet.py $O/dump-$n/trace.txt $W/dry/trace.txt | tee $W/$n.sheet; exit $rc
