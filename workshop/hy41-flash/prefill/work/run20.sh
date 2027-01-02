#!/bin/bash
# run20.sh NAME   ONLY THE COORDINATOR starts this. engine_v20, whole model, three cards, one load, the default path end to end: 1920 tokens and seven text ends (1 2 3 31 33 62 63 of 64), each with exact64 and
# without a switch (same8), then 8 tokens of plain decode. Every bit must be equal (verdict20.py). Start at 54 C memory or less.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/engine_v20; n=${1:-}; L=$W/cards/$n.log
[[ $n =~ ^v20-[a-z0-9-]+$ ]] || { echo "name: v20-..."; exit 2; }; [ ! -e $W/NO-CARDS ] || { cat $W/NO-CARDS; exit 4; }; [ ! -e $L ] || { echo "$n exists already"; exit 2; }
python3 -B $W/modcheck20.py check $R/prefill/src-v20 $O/mod || exit 3; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $W/ready20.ok || { echo "this build has not passed ready20.sh"; exit 3; }
m=$(curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))') || { echo "temperature not readable"; exit 4; }; [ "$m" -le 54 ] || { echo "memory at $m C, start at 54 or less"; exit 4; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
unset ENDS ENDTOK ARMTOK; export PAUSE=12 EXPECT="work on the cards about 25 s (reading 1920 tokens twice 10 s, 14 short texts 5 s, 128 decoded tokens 10 s), pauses about 33 s, loading before that about 30 s"; . $W/engine_args20.sh; mkdir -p $O/dump-$n; engine_args 64 ends $O/dump-$n; rc=0
VJ_LANE=prefill $R/card.sh -c 0,1,2 -t 180 -m exact -d "Hy4.1 release version: read a prompt of 1920 tokens and seven short ones, then write on, and compare every bit with the version of today" $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trows=64\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged, rc=$rc"
[ -e $L ] || exit $rc; python3 -I $W/verdict20.py $L || { [ $rc != 0 ] || rc=5; }; exit $rc
