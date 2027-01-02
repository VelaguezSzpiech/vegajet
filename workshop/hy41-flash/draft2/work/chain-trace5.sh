#!/bin/bash
# chain-raw2.sh   build eng14, gate, replay on the CPU, loop steps, card run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-trace5-127.log; B=/srv/dev-bulk/builds/hy41/draft2
: > gate14.log; for f in $B/eng14/mod/*.hsaco; do $B/eng14/hsaco_gate $f >> gate14.log 2>&1 || { echo "GATE REFUSES $f"; exit 9; }; done
./check/replay28.sh 127 > check/replay28.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay28.out $L | cut -c1-300; exit 9; }
echo "replay clean"
exec ./trace5-run.sh trace5
