#!/bin/bash
# chain9.sh ROWS TEXT...   the texts one after the other; stops at the first FAIL or fault. rc 6 (time was up, decodings kept): once more, four parts at most.
R=/srv/dev/projects/hy41-flash; cd $R/prefill/work; N=$1; shift
for t in "$@"; do ok=
  for p in "" b c d; do n=v9-b$N-$t$p
    ./step_engine9.sh $N $t $n > $n.out 2>&1; rc=$?; j=$(grep -aE '^(JUDGE|PLANT)' $n.out | tail -1 | cut -c1-110); echo "== $n rc=$rc $(date +%T)"
    grep -aE '^(JUDGE|PLANT|AGAINST|PASS|RESULT|still open|NOT FIN)|REFUSED|IronGate|RAS|refused|failed|exists' $n.out | cut -c1-330 | sort -u
    python3 -B $R/loop.py prefill RESULT $n 0 0 "correctness run, $N rows, text $t, rc=$rc, ${j:-no verdict line}; no speed claim" 2>&1 | tail -1 | cut -c1-120
    [ $rc = 0 ] && { ok=1; break; }
    [ $rc = 6 ] || { echo "STOP at $n rc=$rc"; exit $rc; }
    VJ_LANE=prefill $R/card.sh explain $n "rc 6: the time of one job was up, finished decodings are kept on disk, the next part goes on from there" 2>&1 | tail -1 | cut -c1-100; sleep 3
  done
  [ -n "$ok" ] || { echo "STOP: $t not finished after four parts"; exit 6; }; sleep 3
done; echo "ALL TEXTS DONE"; tail -4 STEPS8.tsv
