#!/bin/bash
# chain128.sh   coordinator only: 64 code+tool, then 128 de, 128 code+tool, 128 arms. Each only after rc 0 of the one before; RESULT is filed in between. A job the queue dropped before the start (no line of the engine in the log) is sent again, at most three times; anything else stops the chain. One text per job and a start at 56 C or less: code+tool in one job was stopped by memguard at 82 C junction after 82 s.
cd /srv/dev/projects/hy41-flash/prefill/work
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
one() { local s=$1 n=$2 t=$3 N=$4 r m i try
  for try in 1 2 3 4; do m=; for i in $(seq 180); do m=$(hot); [ -n "$m" ] && [ "$m" -le 56 ] && break; m=; sleep 10; done; [ -n "$m" ] || { echo "cards not cool enough"; return 6; }
    echo "== $N $(date +%T)"; ./$s $n $t $N > cards/$N.out 2>&1; r=$?
    if [ $r != 0 ] && [ -e cards/$N.log ] && ! grep -qv '^gpuq: ' cards/$N.log && grep -q '^gpuq: closed' cards/$N.log && [ $try -lt 4 ]; then
      echo "queue closed before the start, again in 60 s"; [ ! -e NO-CARDS ] || mv NO-CARDS NO-CARDS.cleared-$N-$try; mv cards/$N.log cards/$N.notstarted$try.log; VJ_LANE=prefill ../../card.sh explain $N "never started: queue closed while waiting" > /dev/null 2>&1; sleep 60; continue; fi; break; done
  grep -hE 'RAS|^JUDGE [a-z+]* way [a-z]* rows [0-9]*|forced:|NEW at|^LOCAL [a-z]* rows|worst of all sound|above the limit|GREY|^PASS|RESULT|REFUSED|refused|^ARM|^MEASURED|^HOST|speed passes|still open' cards/$N.out | sort -u | cut -c1-300 | head -60; echo "rc=$r"; tail -n 1 ../../CARD-LOG.tsv | cut -c1-120
  [ $r = 0 ] || return $r; python3 -B ../../loop.py prefill RESULT $N 0 0 "$t, $n rows: PASS by the fixed rule" 2>&1 | tail -1 | cut -c1-120; }
one step_engine10.sh 64 tool v10-b64-tool || exit $?
one step_engine10.sh 64 code v10-b64-code || exit $?
one step_engine11.sh 128 de v11-b128-de || exit $?
one step_engine11.sh 128 tool v11-b128-tool || exit $?
one step_engine11.sh 128 code v11-b128-code
