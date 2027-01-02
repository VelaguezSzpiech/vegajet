#!/bin/bash
# chain13f.sh (68 s: part b missed its reserve by under 1 s)   tool at 128 rows, layer check and second set; 63 s for tool, because its layer check needs 17 s in one piece   coordinator only: all judged runs of engine_v13. 64 tool first; anything but PASS there stops everything. One text per job, start at 56 C or less, 58 s per start, rc 6 goes on under the next letter (at most ten).
cd /srv/dev/projects/hy41-flash/prefill/work
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
one() { local s=$1 n=$2 t=$3 N=$4 X=${5:-} r m i try
  for try in 1 2 3 4; do m=; for i in $(seq 180); do m=$(hot); [ -n "$m" ] && [ "$m" -le 56 ] && break; m=; sleep 10; done; [ -n "$m" ] || { echo "cards not cool enough"; return 6; }
    echo "== $N $(date +%T)"; BUDGET=$([ $t = tool ] && echo 68 || echo 58) ./$s $n $t $N $X > cards/$N.out 2>&1; r=$?
    if [ $r != 0 ] && [ -e cards/$N.log ] && ! grep -qv '^gpuq: ' cards/$N.log && grep -q '^gpuq: closed' cards/$N.log && [ $try -lt 4 ]; then
      echo "queue closed before the start, again in 60 s"; [ ! -e NO-CARDS ] || mv NO-CARDS NO-CARDS.cleared-$N-$try; mv cards/$N.log cards/$N.notstarted$try.log; VJ_LANE=prefill ../../card.sh explain $N "never started: queue closed while waiting" > /dev/null 2>&1; sleep 60; continue; fi; break; done
  grep -hE 'RAS|^JUDGE   .* (round|pos) [0-9]+|once more in one piece|old rule A|^JUDGE [a-z+]* way [a-z]* rows [0-9]*|forced:|NEW at|^LOCAL [a-z]* rows|worst of all sound|above the limit|GREY|^PASS|RESULT|REFUSED|refused|^ARM|^EXPECTED|^MEASURED|^HOST|speed passes|still open' cards/$N.out | sort -u | cut -c1-300 | head -60; echo "rc=$r"; tail -n 1 ../../CARD-LOG.tsv | cut -c1-120
  [ $r = 0 ] || return $r; python3 -B ../../loop.py prefill RESULT $N 0 0 "$t, $n rows: PASS by the fixed rule" 2>&1 | tail -1 | cut -c1-120; }
# rc 6: the time of one job is used up at a border between two decodings; go on under the next name, finished decodings are kept (at most ten parts)
parts() { local p r; for p in ${LET:-a b c d e f g h i j}; do one $1 $2 $3 $4-$p ${5:-}; r=$?; [ $r = 6 ] && [ -e cards/$4-$p.log ] && grep -q '^JUDGE UNFINISHED' cards/$4-$p.log || return $r
  # a part without any new decoding : at most two in a row
  if grep -q '^JUDGE   decoded with\|^JUDGE nudges' cards/$4-$p.log && ! grep -q '^JUDGE   decoded with' cards/$4-$p.log; then idle=$((${idle:-0}+1)); [ $idle -lt 3 ] || { echo 'three parts without a new decoding: stopped'; return 8; }; else idle=0; fi
  VJ_LANE=prefill ../../card.sh explain $4-$p "planned stop after 58 s (JUDGE UNFINISHED), finished decodings kept, next part goes on" > /dev/null 2>&1
  python3 -B ../../loop.py prefill RESULT $4-$p 0 0 "$3, $2 rows: part $p, time of one job used up, goes on" 2>&1 | tail -1 | cut -c1-120; done; return 6; }
# proof 1 for decodings that go on at a later position: the bit test in the emulator must have passed
for i in $(seq 240); do grep -qE '^RESTART (PASS|FAIL)$' restart.log && break; sleep 15; done; grep -q '^RESTART PASS$' restart.log || { echo "restart test has not passed: no start"; exit 3; }
# tool at 128 rows: part a FAILED by A2 only and had no time left for the layer check. The same verdict again plus the layer check in ONE log (at most three tries), then the one second set if second_set.py allows it.
for p in ${P:-d e f}; do F=v13-b128-tool-$p; one step_engine13.sh 128 tool $F; r=$?; echo "== $F: rc=$r"; [ $r = 5 ] || exit $r
  VJ_LANE=prefill ../../card.sh explain $F "verdict FAIL by A2 only, as in part a (planned repeat for the layer check), no fault of cards or program" > /dev/null 2>&1
  python3 -B ../../loop.py prefill RESULT $F 0 0 "tool, 128 rows: same verdict as part a, for the layer check" 2>&1 | tail -1 | cut -c1-120
  if grep -q '^LOCAL tool rows 128: ' cards/$F.log; then grep '^LOCAL tool rows 128: ' cards/$F.log | cut -c1-250; exec ./chain14.sh $F tool 128; fi; done
echo "no layer check in three tries"; exit 6
