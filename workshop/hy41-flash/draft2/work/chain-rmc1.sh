#!/bin/bash
# chain-relay2.sh   build, whole-model replay on the CPU, check log, loop steps, card run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-rmc1-127.log
rm -f /srv/dev-bulk/builds/hy41/draft2/eng9/hy41_engine; ./build9.sh > build9.out 2>&1; cat build9.out; grep -q '^rc 0' build9.out || exit 1
B=/srv/dev-bulk/builds/hy41/draft2; (cd $B/w2 && g++ -std=c++20 -O1 -w -I. -I$B/eng9/cmake/generated -Iinclude tools/hsaco_gate_main.cpp $B/eng9/obj/{hsaco_gate,hsaco_bundle,grid_planner,vram_planner,gguf_reader}.o -o $B/eng9/hsaco_gate) || { echo "no gate tool"; exit 1; }
: > gate9.log; for f in $B/eng9/mod/*.hsaco; do $B/eng9/hsaco_gate $f >> gate9.log 2>&1 || { echo "GATE REFUSES $f"; tail -n 2 gate9.log; exit 9; }; done; echo "gate: $(grep -c 'gate PASS' gate9.log) modules pass"
./check/replay14.sh 127 > check/replay14.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] && [ "$(grep -ac '^EXACT' $L)" -ge 6 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay14.out $L | cut -c1-300; exit 9; }
{ cat ../../decode3/work/rmc/v62-bits-*.log | grep -aE "BITS|PASS|DIFFER|WRONG"; cat ../../decode3/work/rmc/base-rmk-*.log ../../decode3/work/rmc/v62-repro-*.log | grep -E "^vj_hy41_rm[kc]_"; (cd /srv/dev-bulk/builds/hy41/draft2/w2 && ../list/test_rows "ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64" | tail -n 3); grep -aE 'EXACT|address check|QUEUE|CHECK|^rc' $L; echo "simulator 3d90b9a1ce3b"; } > rmc-check.log
grep -qE 'FAIL|DIFFERENT|WRONG' rmc-check.log && { echo "check log not clean"; grep -nE 'FAIL|DIFFERENT|WRONG' rmc-check.log | head -n 5; exit 9; }
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 1 | cut -c1-200; }
l MEASURE draft2/work/cards/relay3.log "pass over 4 rows 16.06 to 16.15 ms; parts from trace3: attention 5.9 with core 2.35"; l RANK attention_core 2351 1831 "largest block of the pass"; l LOOKUP "decode3 versions 1 to 7.3 (work/rmc), rmk one gate read is slower at k = 4 (few2)"
l PROVE hy41-draft2-rmc; l CPU hy41-draft2-rmc
exec ./rmc1-run.sh rmc1
