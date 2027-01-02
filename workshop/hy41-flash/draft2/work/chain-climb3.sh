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
l MEASURE split/work/cards/krow4b.log "drafts 216.0 code, raw 148.6 in climb22"
l RANK "six kernel forms for passes over several rows and the draft step; engram3 for several rows" 13027 11846 "largest parts of a round: ffn_out, down, attention, Engram"
l LOOKUP "RAW-RACE.md, LEARNED.tsv: engram3 measured for one row only (-98), kernel forms not on the cards yet"
l PROVE $2; l CPU $2
exec ./$1-run.sh ${3:-${1}1}
