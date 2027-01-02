#!/bin/bash
# chain-copy1.sh   waits for the build, replays the arms on the CPU, writes the check log, goes through the loop and starts copy1
cd /srv/dev/projects/hy41-flash/draft2/work; E8=/srv/dev-bulk/builds/hy41/draft2/eng8; L=check/replay-copy1-127.log
until grep -q '^rc ' $1 2>/dev/null; do sleep 5; done; grep -q '^rc 0' $1 || { echo "build failed"; exit 1; }
grep -qa 'MEASURED COPY' $E8/hy41_engine || { echo "engine without @copy"; exit 1; }
sed 's/$//' check/index7.txt > check/index8.txt; ./check/replay10.sh 127 > check/replay10.out 2>&1
grep -a 'MEASURED COPY' $L | cut -c1-260 | sed -E 's/ffn\+dense[^ @]*gu64/B/'
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && grep -qa 'MEASURED COPY' $L && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] || { echo "REPLAY NOT CLEAN: card run not submitted"; tail -5 check/replay10.out | cut -c1-300; exit 9; }
{ grep -aE 'MEASURED (SPEC|COPY)|EXACT|address check|QUEUE|CHECK|^rc' $L; cat listsim/sim.log; } > copy1-check.log
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -1 | cut -c1-300; }
l MEASURE draft2/work/cards/full1.log "code, k = 4: experts 5.1 ms, attention 5.9, sites 2.6, router/choice/ffn_out 2.8, Engram+head+layer 0 2.2, expert list 0.73 a pass"
l RANK expert_list 728 250 "largest distance from its own forecast (144); the copied drafts save the whole draft step of 1.5 ms on repeated text"
l LOOKUP "full1 (list MEASURED 17.8 us a layer at k=4), listsim, ffn/work/verify/match_judge.py on copyref"
l PROVE hy41-draft2-copy; l CPU hy41-draft2-copy; exec ./copy1-run.sh copy1
