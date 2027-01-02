#!/bin/bash
# chain-raw8.sh   build eng15, gate, replay on the CPU, loop step, card run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-raw8-127.log; B=/srv/dev-bulk/builds/hy41/draft2
./build15.sh || exit 2
[ "$(strings $B/eng15/hy41_engine | grep -c trips2)" -ge 1 ] || { echo "engine without @trips2"; exit 2; }
: > gate15.log; for f in $B/eng15/mod/*.hsaco; do $B/eng15/hsaco_gate $f >> gate15.log 2>&1 || { echo "GATE REFUSES $f"; exit 9; }; done; echo "gates ok"
./check/replay30.sh 127 > check/replay30.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] && [ "$(grep -ac '^EXACT' $L)" -ge 6 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay30.out $L | cut -c1-300; exit 9; }
echo "replay clean"; grep -a 'CHECK odd' $L | cut -c1-120
python3 -B ../../loop.py draft2 CPU draft2-downsl,draft2-gate1,draft2-core2,hy41_trips2,decode3-engram2-base137 2>&1 | tail -n 2 | cut -c1-250
exec ./raw8-run.sh raw8
