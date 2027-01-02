#!/bin/bash
# run_short.sh NAME   ONLY THE COORDINATOR starts this. Ten texts of exactly 2040 1985 129 64 63 33 17 3 2 1 tokens, exact64 against way 31, whole model, three cards, one load. Rule: verdict_short.py. Start at 50 C memory or less.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/plain/v21t; O=/srv/dev-bulk/builds/hy41/plain/engine_v21t; n=${1:-}
[[ $n =~ ^[a-z0-9-]+$ ]] || { echo "name: a-z 0-9 -"; exit 2; };
for f in $W/NO-CARDS $R/plain/work/NO-CARDS; do [ ! -e $f ] || { cat $f; exit 4; }; done; [ ! -e $R/plain/work/cards/$n.log ] || { echo "$n exists already"; exit 2; }
python3 -B $W/modcheck21.py check $S $O/mod; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $W/checked.ok || { echo "this build has not passed check.sh"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
m=$(curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))') || { echo "temperature not readable"; exit 4; }; [ "$m" -le 50 ] || { echo "memory at $m C, start at 50 or less"; exit 4; }
export ENDS=$(cat $W/endslist) ENDFILE=$R/plain/work/v21/prompts/p2049.i32 PAUSE=15 ENDTOK=8 EXPECT="$(cat $W/forecast.txt)"; . $W/engine_args21.sh; mkdir -p $O/dump-$n; engine_args 64 ends $O/dump-$n; rc=0
VJ_LANE=plain $R/card.sh -c 0,1,2 -t 180 -m exact -d "Prefill on the whole model, very short prompts from 1 to 64 tokens and two very long ones: does the new release give exactly the same answer as the slow reference?" $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $R/plain/work/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged, rc=$rc"; v=0; python3 -I $W/verdict_short.py $R/plain/work/cards/$n.log || v=$?; [ $rc != 0 ] && exit $rc; exit $v
