#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spd/src
w=../work
for n in "$@"; do
 test ! -e "$w/cards/$n.log"; test -f ../../sprint-1227b/ADMIT
 python3 -B - <<'PY'
import sys
sys.path[:0]=['../work','tests/hy41_sprint'];import certify
certify.cold();certify.queue()
PY
 rc=0; bash $w/test.sh "$n" > "$w/$n.runner" 2>&1 || rc=$?; echo $rc > "$w/$n.rc"; tail -4 "$w/$n.runner" | cut -c1-240
 if ((rc)); then exit "$rc"; fi
 python3 -B ../../loop.py spd RESULT "$n" 0 0 'Synthetic suffix launch smoke, five positions through 1048064 context, not a recall or speed claim'
 job=$(awk '/^job /{print $2}' "$w/cards/$n.log"); commit=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["commit"][:8])' "$w/$n.json")
 printf '%s\tD\t%s\t-\t8c872fe2\t%s\tbash ../work/test.sh %s\tverified synthetic suffix launch smoke 65536/200000/262144/980144/1048064; not real history or speed\t%s\tcheck logs\n' "$(date -u +%T)" "$n" "$commit" "$n" "$job" >> ../../sprint-1227b/LEDGER.tsv
done
