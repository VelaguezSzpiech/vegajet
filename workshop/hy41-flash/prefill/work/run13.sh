#!/bin/bash
# engine_v13: build, dry runs, replays of every job of chain13.sh, one of them with a forced decoding
cd /srv/dev/projects/hy41-flash/prefill/work; export LANE=heavy EXPECT=replay; mkdir -p /srv/dev-bulk/builds/hy41/prefill/engine_v13
./build_engine13.sh mod engine > build13.log 2>&1 || { echo "build failed"; grep error build13.log | cut -c1-300; exit 1; }
SIZES="64 128" ./build_engine13.sh dry > dry13.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry13.log) of $(grep -c '^== dry' dry13.log)"; grep -E 'FATAL|FAIL|refused' dry13.log | head
f='^(SPOILT|JUDGE   decoded|JUDGE   the last|JUDGE +nudge 1:|QUEUE card 0|CHECK (launches|card)|rc|==|FATAL|ARM .*(caches|FAIL)|JUDGE [a-z]* way [a-z]* rows [0-9]*|LOCAL [a-z]* rows|/srv.*Killed)'
# 88704 bytes: choices of one position. Read back 1 to 130 plain, 131 to 260 nudge 1; word 10560 + 512 + 3: layer 20, fourth expert. So nudge 1 differs at position 66 and the decoding must go on at 64.
VJ_REPLAY_CHOICE=88704,197,11075,5 REPLAYS='64 tool' ./build_engine13.sh replay > replay13f.log 2>&1; grep -E "$f" replay13f.log | cut -c1-200
REPLAYS=$'64 tool\n64 de\n64 code\n128 de\n128 tool\n128 code\n128 tool --split\n128 arms --arms\n128 arms --arms-without-split' ./build_engine13.sh replay > replay13.log 2>&1; grep -E "$f" replay13.log | cut -c1-170
