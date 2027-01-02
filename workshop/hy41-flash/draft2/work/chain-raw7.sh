#!/bin/bash
# chain-raw2.sh   build eng14, gate, replay on the CPU, loop steps, card run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-raw7-127.log; B=/srv/dev-bulk/builds/hy41/draft2
./build14.sh || exit 2
: > gate14.log; for f in $B/eng14/mod/*.hsaco; do $B/eng14/hsaco_gate $f >> gate14.log 2>&1 || { echo "GATE REFUSES $f"; exit 9; }; done
./check/replay26.sh 127 > check/replay26.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] && [ "$(grep -ac '^EXACT' $L)" -ge 8 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay26.out $L | cut -c1-300; exit 9; }
echo "replay clean"
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 1 | cut -c1-200; }
l CPU hy41_site_poll1,plain-first-last,draft2-trips; exec ./raw7-run.sh raw7
