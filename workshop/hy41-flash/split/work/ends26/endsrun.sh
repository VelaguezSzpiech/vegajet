#!/bin/bash
# endsrun.sh NAME   ONLY THE COORDINATOR starts this. Whole model, three cards, one load: eleven text ends in partly filled batches (65 97 127 129 130 131 159 161 190 191 1887 tokens), each with exact64, bundle (way 26) and attsmall (way 30),
# then 8 tokens of plain decode. Every bit must be equal (verdict26.py). No speed claim. Start at 54 C memory or less.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/split/work; D=$W/ends26; O=/srv/dev-bulk/builds/hy41/split10/be2; n=${1:?name}; L=$W/cards/$n.log
[ ! -e $W/NO-CARDS ] || { cat $W/NO-CARDS; exit 4; }; [ ! -e $L ] || { echo "$n exists already"; exit 2; }
(cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $D/ready.ok || { echo "this build has not passed gate.sh"; exit 3; }
m=$(curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))') || { echo "temperature not readable"; exit 4; }; [ "$m" -le 54 ] || { echo "memory at $m C, start at 54 or less"; exit 4; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }; rc=0
export STATE=$D/state DEC=$D/state/dec BUDGET=160 PAUSE=12 ARMTOK=1920 ENDS=$(cat $D/cardlist) ENDTOK=8 EXPECT="work on the cards about 50 s (1887 tokens three times, 30 short texts, 264 decoded tokens), pauses about 55 s, loading before that about 30 s"; mkdir -p $STATE $O/dump-$n; . $D/engine_args26.sh; engine_args 64 ends $O/dump-$n --bundle --ends-also attsmall
VJ_LANE=split $R/card.sh -c 0,1,2 -t 180 -m exact -d "Hy4.1 reading short and long prompts that end in the middle of a batch, then writing on: do the two faster versions give every bit of today?" $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged, rc=$rc"
[ -e $L ] || exit $rc; python3 -I $D/verdict26.py $L || { [ $rc != 0 ] || rc=5; }; exit $rc
