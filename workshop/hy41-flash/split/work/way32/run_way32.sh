#!/bin/bash
# run_way32.sh NAME   ONLY THE COORDINATOR starts this. Whole model, three cards, one load: 1920 positions, exact64, rows128all (way 31) and rows256 (way 32), forwards and backwards, pauses of 14 s, start at 50 C memory or less. Rule: verdict32.py
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/split10/w256; O=/srv/dev-bulk/builds/hy41/split10/be32; n=$1; l=exact64,rows128all,rows256
[[ $n =~ ^[a-z0-9-]+$ ]] || { echo "name: a-z 0-9 -"; exit 2; };
for f in $W/NO-CARDS $R/split/work/NO-CARDS; do [ ! -e $f ] || { cat $f; exit 4; }; done; [ ! -e $R/split/work/cards/$n.log ] || { echo "$n exists already"; exit 2; }
python3 -B /srv/dev/projects/hy41-flash/split/work/way32/../rows256/modcheck32.py check $S $O/mod; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $W/checked.ok || { echo "this build has not passed check32.sh"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
m=$(curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))') || { echo "temperature not readable"; exit 4; }; [ "$m" -le 50 ] || { echo "memory at $m C, start at 50 or less"; exit 4; }
export BUDGET=160 PAUSE=14 ARMTOK=1920 EXPECT="$(cat $W/forecast.txt)"; . $W/engine_args32.sh; mkdir -p $O/dump-$n; engine_args 64 arms $O/dump-$n --arm-list $l; rc=0
VJ_LANE=split $R/card.sh -c 0,1,2 -t 180 -p hy41-prefill-rows256 -d "Prefill on the whole model, 1920 prompt tokens: is reading 256 tokens at once faster than 128, with exactly the same results?" $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $R/split/work/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged, rc=$rc"; v=0; python3 -I $W/verdict32.py $R/split/work/cards/$n.log || v=$?; [ $rc != 0 ] && exit $rc; exit $v
