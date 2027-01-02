#!/bin/bash
# chain-raw2.sh   build eng12, gate, replay on the CPU, loop steps, card run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-raw6-127.log; B=/srv/dev-bulk/builds/hy41/draft2
: > gate12.log; for f in $B/eng12/mod/*.hsaco; do $B/eng12/hsaco_gate $f >> gate12.log 2>&1 || { echo "GATE REFUSES $f"; exit 9; }; done
./check/replay25.sh 127 > check/replay25.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] && [ "$(grep -ac '^EXACT' $L)" -ge 6 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay25.out $L | cut -c1-300; exit 9; }
echo "replay clean"
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 1 | cut -c1-200; }
exec ./raw6-run.sh raw6
