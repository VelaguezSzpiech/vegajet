#!/bin/bash
# chain15.sh [WAY] [ROWS]   coordinator only: the verdict series of engine_v15, ROWS = 64 (default, the approved size) or 128, WAY = --all64 (default), --values or --dense. German with planted errors first, then tool, then code; anything but PASS stops everything.
# One text per job, start at 56 C or less, 58 s per start (tool 63 s: its layer check of 130 rows did not fit into 58), rc 6 goes on under the next letter, a to p (sixteen parts). rc 8 (state read too slowly, or no new decoding in a start) stops the chain. The speed load is a start of its own: step_engine15.sh 128 arms NAME LIST.
cd /srv/dev/projects/hy41-flash/prefill/work
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
one() { local s=$1 n=$2 t=$3 N=$4 X=${5:-} r m i try
  for try in 1 2 3 4; do m=; for i in $(seq 180); do m=$(hot); [ -n "$m" ] && [ "$m" -le 56 ] && break; m=; sleep 10; done; [ -n "$m" ] || { echo "cards not cool enough"; return 6; }
    echo "== $N $(date +%T)"; BUDGET=$([ $t = tool ] && echo 68 || echo 58) ./$s $n $t $N $X > cards/$N.out 2>&1; r=$?
    if [ $r != 0 ] && [ -e cards/$N.log ] && ! grep -qv '^gpuq: ' cards/$N.log && grep -q '^gpuq: closed' cards/$N.log && [ $try -lt 4 ]; then
      echo "queue closed before the start, again in 60 s"; [ ! -e NO-CARDS ] || mv NO-CARDS NO-CARDS.cleared-$N-$try; mv cards/$N.log cards/$N.notstarted$try.log; VJ_LANE=prefill ../../card.sh explain $N "never started: queue closed while waiting" > /dev/null 2>&1; sleep 60; continue; fi; break; done
  grep -hE 'RAS|^JUDGE   .* (round|pos) [0-9]+|once more in one piece|old rule A|^JUDGE [a-z+]* way [a-z]* rows [0-9]*|forced:|NEW at|^LOCAL [a-z]* rows|worst of all sound|above the limit|GREY|^PASS|RESULT|REFUSED|refused|^ARM|^EXPECTED|^MEASURED|^HOST|speed passes|still open' cards/$N.out | sort -u | cut -c1-300 | head -60; echo "rc=$r"; tail -n 1 ../../CARD-LOG.tsv | cut -c1-120
  [ $r = 0 ] || return $r; python3 -B ../../loop.py prefill RESULT $N 0 0 "$t, $n rows: PASS by the fixed rule" 2>&1 | tail -1 | cut -c1-120; }
# rc 6: the time of one job is used up at a border between two decodings; go on under the next name, finished decodings are kept (at most sixteen parts)
parts() { local p r; for p in a b c d e f g h i j k l m n o p; do one $1 $2 $3 $4-$p ${5:-}; r=$?; [ $r = 6 ] && [ -e cards/$4-$p.log ] && grep -q '^JUDGE UNFINISHED' cards/$4-$p.log || return $r
  VJ_LANE=prefill ../../card.sh explain $4-$p "planned stop after 58 s (JUDGE UNFINISHED), finished decodings kept, next part goes on" > /dev/null 2>&1
  python3 -B ../../loop.py prefill RESULT $4-$p 0 0 "$3, $2 rows: part $p, time of one job used up, goes on" 2>&1 | tail -1 | cut -c1-120; done; return 6; }
WAY=${1:---all64}; ROWS=${2:-64}; [[ $WAY =~ ^--(all64|values|dense|latents)$ && $ROWS =~ ^(64|128)$ ]] || { echo "--all64, --values or --dense; 64 or 128"; exit 2; }
grep -q '^RESTART PASS$' restart.log || { echo "restart test has not passed: no start"; exit 3; }
for t in de tool code; do parts step_engine15.sh $ROWS $t v15-b$ROWS-${WAY#--}-$t $WAY; r=$?; echo "== $ROWS $t $WAY: rc=$r"; [ $r = 0 ] || exit $r; done; echo "DONE: all three texts passed with $WAY. Kept decodings: $(du -shL ../state15 | cut -f1) in prefill/state15, to delete once the verdicts are filed"
