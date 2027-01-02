#!/bin/bash
# chain-one.sh   after build16: gates, replay on the CPU, proof, loop steps, single-change run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-$1-127.log; E=/srv/dev-bulk/builds/hy41/draft2/eng16
# replay done 02:02, same engine and arms
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -ac '^EXACT' $L)" -ge 4 ] || { echo "REPLAY NOT CLEAN"; tail -n 8 check/replay-$1.out | cut -c1-300; exit 9; }
{ echo "replay of the arms of $1-run.sh, $(date): flow, launches, addresses; no kernel is computed"; grep -a 'address check\|refused calls' $L | sort | uniq -c; echo PASS; } > check/$1-check.log; cat check/$1-check.log
cd ../src; git add proofs/$2; git commit -qm "hy41/draft2: proof of the single-change run

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: <session-link> cd ../work
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 2 | cut -c1-250; }
l MEASURE draft2/work/cards/trace9.log "verify pass per launch at 2 to 4 rows; host work ends last in the long draft steps (climb51)"
l RANK "host: launch lists of the next pass kept and patched; first doorbells of the pass; wide bounds" 13274 11780 "host work beside the draft step 1000 us, empty queue 6 times at the start of a pass"
l LOOKUP "RAW-RACE.md, LEARNED.tsv: relay sites measured in the verify pass (16 to 19 us); early gate tiles measured in the plain step (-25)"
l PROVE $2; l CPU $2
exec ./$1-run.sh ${3:-${1}1}
