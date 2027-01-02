#!/bin/bash
# chain-one.sh   after build16: gates, replay on the CPU, proof, loop steps, single-change run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-$1-127.log; E=/srv/dev-bulk/builds/hy41/draft2/eng16
./check/replay-$1.sh 127 > check/replay-$1.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -ac '^EXACT' $L)" -ge 4 ] || { echo "REPLAY NOT CLEAN"; tail -n 8 check/replay-$1.out | cut -c1-300; exit 9; }
{ echo "replay of the arms of $1-run.sh, $(date): flow, launches, addresses; no kernel is computed"; grep -a 'address check\|refused calls' $L | sort | uniq -c; echo PASS; } > check/$1-check.log; cat check/$1-check.log
cd ../src; git add proofs/$2; git commit -qm "hy41/draft2: proof of the single-change run

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: <session-link> cd ../work
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 2 | cut -c1-250; }
l MEASURE draft2/work/cards/two1.log "engram2 with one fetch target 6824, full list 6890, without engram2 6940, base 7201"
l RANK "tails: code of the next kernel" 6824 6790 "a second fetch target costs 66 us a step; shared blocks should make tails nearly free"
l LOOKUP "RAW-RACE.md, LEARNED.tsv, plain NOTES (second fetch target slows out), raw8, one1: nothing of this measured before"
l PROVE $2; l CPU $2
exec ./$1-run.sh ${3:-${1}1}
