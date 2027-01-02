#!/bin/bash
# run_ends32.sh A|B|C NAME   only after way 32 is KEEP in run_way32.sh. ONLY THE COORDINATOR starts this. Text ends of rows256 against exact64, one of three loads, whole model, three cards. Rule: verdict_ends32.py. Start at 50 C memory or less.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/split10/w256; O=/srv/dev-bulk/builds/hy41/split10/be32; p=${1:-}; n=${2:-}; case $p in A|B|C) w=(--rows256);; *) echo "first A, B or C, then a name"; exit 2;; esac
[[ $n =~ ^[a-z0-9-]+$ ]] || { echo "name: a-z 0-9 -"; exit 2; };
for f in $W/NO-CARDS $R/split/work/NO-CARDS; do [ ! -e $f ] || { cat $f; exit 4; }; done; [ ! -e $R/split/work/cards/$n.log ] || { echo "$n exists already"; exit 2; }
python3 -B /srv/dev/projects/hy41-flash/split/work/way32/../rows256/modcheck32.py check $S $O/mod; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
grep -q "$(sha256sum $O/SHA256SUMS.engine | cut -c1-64)" $W/checked.ok || { echo "this build has not passed check32.sh"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
m=$(curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))') || { echo "temperature not readable"; exit 4; }; [ "$m" -le 50 ] || { echo "memory at $m C, start at 50 or less"; exit 4; }
export ENDS=$(cat $W/ends$p) PAUSE=18 ENDTOK=8 ARMTOK=1920 EXPECT="every length bit-equal to exact64, junction about 75 C (ESTIMATE from rows-ends31a), about 110 to 155 s (DERIVED); stopped only by card.sh"; . $W/engine_args32.sh; mkdir -p $O/dump-$n; engine_args 64 ends $O/dump-$n "${w[@]}"; rc=0
VJ_LANE=split $R/card.sh -c 0,1,2 -t 180 -m exact -d "Prefill on the whole model, prompts that end in the middle of a block: does reading 256 tokens at once give exactly the same answer as the slow reference?" $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $n $rc "$b" >> $R/split/work/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed: $n" | tee $W/NO-CARDS; exit 9; }
echo "RAS unchanged, rc=$rc"; v=0; python3 -I $W/verdict_ends32.py $R/split/work/cards/$n.log $p || v=$?; [ $rc != 0 ] && exit $rc; exit $v
