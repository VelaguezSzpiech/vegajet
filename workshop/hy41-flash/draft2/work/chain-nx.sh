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
l MEASURE draft2/work/cards/trace8.log "new base 6888; sum per card 7616 with stamps"
l RANK "cold code of attention and expert launches" 6888 6850 "SPREAD tails made preloading nearly free; attention and expert followers are not preloaded today"
l LOOKUP "RAW-RACE.md, LEARNED.tsv, ffn/work/cold/cold-rank.log: only site and split_pick followers were ever kept; owner list of parked items does not name code preloading"
l PROVE $2; l CPU $2
exec ./$1-run.sh ${3:-${1}1}
