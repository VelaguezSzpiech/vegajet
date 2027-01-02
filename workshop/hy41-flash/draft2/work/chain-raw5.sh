#!/bin/bash
# chain-raw2.sh   build eng11, gate, replay on the CPU, loop steps, card run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-raw5-127.log; B=/srv/dev-bulk/builds/hy41/draft2
./build11.sh > build11.out 2>&1; grep -q '^rc 0' build11.out && [ -x $B/eng11/hy41_engine ] || { tail -n 5 build11.out; exit 1; }
(cd $B/w5 && g++ -std=c++20 -O1 -w -I. -I$B/eng11/cmake/generated -Iinclude tools/hsaco_gate_main.cpp $B/eng11/obj/{hsaco_gate,hsaco_bundle,grid_planner,vram_planner,gguf_reader}.o -o $B/eng11/hsaco_gate) || exit 1
: > gate11.log; for f in $B/eng11/mod/*.hsaco; do $B/eng11/hsaco_gate $f >> gate11.log 2>&1 || { echo "GATE REFUSES $f"; exit 9; }; done
./check/replay24.sh 127 > check/replay24.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] && [ "$(grep -ac '^EXACT' $L)" -ge 6 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay24.out $L | cut -c1-300; exit 9; }
echo "replay clean"
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 1 | cut -c1-200; }
grep -q 'waits rc=[^0]\|lists rc=[^0]' check11.out && { echo "LISTS OR WAITS FAIL"; exit 9; }; [ "$(grep -c 'waits rc=0' check11.out)" = 4 ] && grep -q 'lists rc=0' check11.out || { echo "LISTS OR WAITS NOT DONE"; exit 9; }
echo READY
