#!/bin/bash
# run_ends31.sh both|29 NAME   both: only after way 31 is KEEP in run_way31.sh; 29: way 29 alone if it is not. ONLY THE COORDINATOR starts this. Text ends of rows128all (31) and rows128 (29) against exact64 in one load, whole model, three cards. Rule: verdict_ends.py. Start at 50 C memory or less.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/plain/way31b; O=/srv/dev-bulk/builds/hy41/plain/engine_way31b; p=${1:-}; n=${2:-}; case $p in both) w=(--rows128all --ends-also rows128);; 29) w=(--rows128);; *) echo "first both or 29, then a name"; exit 2;; esac
[[ $n =~ ^[a-z0-9-]+$ ]] || { echo "name: a-z 0-9 -"; exit 2; };
for f in $W/NO-CARDS $R/plain/work/NO-CARDS; do [ ! -e $f ] || { cat $f; exit 4; }; done; [ ! -e $R/plain/work/cards/$n.log ] || { echo "$n exists already"; exit 2; }
python3 -B $W/modcheck31.py check $S $O/mod; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $W/checked.ok || { echo "this build has not passed check31.sh"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
m=$(curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))') || { echo "temperature not readable"; exit 4; }; [ "$m" -le 50 ] || { echo "memory at $m C, start at 50 or less"; exit 4; }
export ENDS=$(cat $W/endslist) PAUSE=18 ENDTOK=8 ARMTOK=1920 EXPECT="$(cat $W/forecast_ends.txt)"; . $W/engine_args31.sh; mkdir -p $O/dump-$n; engine_args 64 ends $O/dump-$n "${w[@]}"; rc=0
VJ_LANE=plain $R/card.sh -c 0,1,2 -t 180 -m exact -d "Prefill on the whole model, prompts that end in the middle of a block: do the two ways of reading 128 tokens at once give exactly the same answer as the slow reference?" $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $R/plain/work/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged, rc=$rc"; v=0; python3 -I $W/verdict_ends.py $R/plain/work/cards/$n.log ${p#both} || v=$?; [ $rc != 0 ] && exit $rc; exit $v
