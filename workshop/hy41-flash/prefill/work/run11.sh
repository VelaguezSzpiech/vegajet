#!/bin/bash
# engine_v11 (engine_v10 with the corrected comparison of the arms): build, dry runs, replay of the 128-row speed load and the pair
cd /srv/dev/projects/hy41-flash/prefill/work; export LANE=heavy
./build_engine11.sh mod engine > build11.log 2>&1 || { echo "build failed"; tail -5 build11.log | cut -c1-300; exit 1; }
SIZES="128" ./build_engine11.sh dry > dry11.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry11.log) of $(grep -c '^== dry' dry11.log)"; grep -E 'FATAL|FAIL|refused' dry11.log | head
REPLAYS=$'128 speed --arms\n128 pair --arms\n128 code+tool\n128 de' ./build_engine11.sh replay > replay11.log 2>&1
grep -E '^(HOST|QUEUE|CHECK (launches|card)|rc|==|FATAL|ARM|LOCAL .*rows [0-9]|/srv.*Killed|speed passes)' replay11.log | grep -v 'all logits' | cut -c1-200
