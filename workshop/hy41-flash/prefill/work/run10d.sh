#!/bin/bash
# final engine_v10 for the 64-row job: build, dry runs, replays in the order of the card jobs
cd /srv/dev/projects/hy41-flash/prefill/work; export LANE=heavy
./build_engine10.sh engine > build10.log 2>&1 || { echo "build failed"; grep error build10.log | cut -c1-300; exit 1; }
sed -i 's/for m in code de tool speed pair/for m in code de tool code+tool speed pair/' build_engine10.sh
SIZES="64 128" ./build_engine10.sh dry > dry10.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry10.log) of $(grep -c '^== dry' dry10.log)"; grep -E 'FATAL|FAIL|refused' dry10.log | head
f='^(HOST|QUEUE|CHECK (kernels|launches|card)|rc|==|FATAL|ARM|SPOILT|LOCAL|/srv.*Killed|memguard|speed passes)'; o='LOCAL   layer|LOCAL PLANT|worst of|all logits'
VJ_REPLAY_SPOIL=79321088 REPLAYS=$'64 code' ./build_engine10.sh replay > replay10s.log 2>&1; grep -E "$f" replay10s.log | grep -vE "$o" | cut -c1-220; ls -l /srv/dev-bulk/builds/hy41/prefill/engine_v10/dump-dry/grey-* ; rm -f /srv/dev-bulk/builds/hy41/prefill/engine_v10/dump-dry/grey-*
REPLAYS=$'64 de\n64 code+tool' ./build_engine10.sh replay > replay10d.log 2>&1; grep -E "$f" replay10d.log | grep -vE "$o" | cut -c1-220; echo "READY for 64"
REPLAYS=$'128 de\n128 code+tool\n128 pair --arms\n128 speed --arms' ./build_engine10.sh replay > replay10e.log 2>&1; grep -E "$f" replay10e.log | grep -vE "$o" | cut -c1-220
