#!/bin/bash
# final engine_v10: build, dry runs, replays of all exact cases, the pair with four arms, the savings; all under the 1.5 GiB limit
cd /srv/dev/projects/hy41-flash/prefill/work; export LANE=heavy
./build_engine10.sh engine > build10.log 2>&1 || { echo "build failed"; grep error build10.log | cut -c1-300; exit 1; }
SIZES="64 128" ./build_engine10.sh dry > dry10.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry10.log) of $(grep -c '^== dry' dry10.log)"; grep -E 'FATAL|FAIL|refused' dry10.log | head
REPLAYS=$'128 tool\n64 tool\n64 de\n64 code\n128 pair --arms\n128 speed --arms' ./build_engine10.sh replay > replay10c.log 2>&1
grep -E '^(HOST|QUEUE|CHECK (kernels|launches|card|odd)|rc|==|FATAL|ARM|LOCAL|/srv.*Killed|memguard|speed passes)' replay10c.log | grep -vE 'LOCAL   layer|LOCAL PLANT|worst of' | cut -c1-240
