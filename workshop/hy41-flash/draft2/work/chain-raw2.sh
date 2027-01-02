#!/bin/bash
# chain-raw2.sh   build eng10, gate, replay on the CPU, loop steps, card run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-raw2-127.log; B=/srv/dev-bulk/builds/hy41/draft2
./build10.sh > build10.out 2>&1; grep -q '^rc 0' build10.out && [ -x $B/eng10/hy41_engine ] || { tail -n 5 build10.out; exit 1; }
(cd $B/w2 && g++ -std=c++20 -O1 -w -I. -I$B/eng10/cmake/generated -Iinclude tools/hsaco_gate_main.cpp $B/eng10/obj/{hsaco_gate,hsaco_bundle,grid_planner,vram_planner,gguf_reader}.o -o $B/eng10/hsaco_gate) || exit 1
: > gate10.log; for f in $B/eng10/mod/*.hsaco; do $B/eng10/hsaco_gate $f >> gate10.log 2>&1 || { echo "GATE REFUSES $f"; exit 9; }; done
./check/replay21.sh 127 > check/replay21.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] && [ "$(grep -ac '^EXACT' $L)" -ge 6 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay21.out $L | cut -c1-300; exit 9; }
echo "replay clean"
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 1 | cut -c1-200; }
l CARD ram1b; l LEARN 607 640 "@ram: 640 us at 4 rows, 400 at 2, 100 to 200 at 1 (forecast 500), en 164.2 -> 168.5, code 189.4 -> 193.9; @touch refuted: 0 to 60 us slower, the lines it touches were not the cause"
l MEASURE draft2/work/cards/raw1b.log "sites 1248, q_a 577, ffn_out 548 us of 8396 with stamps"; l RANK sites 1248 1115 "half of the waves idle after loading; x8 link decides the last line"; l LOOKUP "relay at one row loses (DERIVED), sending inside products refuted"
l PROVE draft2-site-mix,plain-qa-wide; l CPU draft2-site-mix,plain-qa-wide
exec ./raw2-run.sh raw2
