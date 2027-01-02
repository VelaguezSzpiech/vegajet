#!/bin/bash
# chain-raw2.sh   build eng10, gate, replay on the CPU, loop steps, card run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-raw4-127.log; B=/srv/dev-bulk/builds/hy41/draft2
./build10.sh > build10.out 2>&1; grep -q '^rc 0' build10.out && [ -x $B/eng10/hy41_engine ] || { tail -n 5 build10.out; exit 1; }
(cd $B/w2 && g++ -std=c++20 -O1 -w -I. -I$B/eng10/cmake/generated -Iinclude tools/hsaco_gate_main.cpp $B/eng10/obj/{hsaco_gate,hsaco_bundle,grid_planner,vram_planner,gguf_reader}.o -o $B/eng10/hsaco_gate) || exit 1
: > gate10.log; for f in $B/eng10/mod/*.hsaco; do $B/eng10/hsaco_gate $f >> gate10.log 2>&1 || { echo "GATE REFUSES $f"; exit 9; }; done
./check/replay23.sh 127 > check/replay23.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] && [ "$(grep -ac '^EXACT' $L)" -ge 4 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay23.out $L | cut -c1-300; exit 9; }
echo "replay clean"
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 1 | cut -c1-200; }
l MEASURE draft2/work/cards/raw3.log "gate/up 901, down 706 us of 8203 with stamps"; l RANK experts 1607 1353 "tail and start of two launches a layer"; l LOOKUP "split NOTES: one-row gate/up alone refuted; dsexp and x64 history"
l PROVE hy41-split-join; l CPU hy41-split-join
exec ./raw4-run.sh raw4
