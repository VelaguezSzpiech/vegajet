#!/bin/bash
# build engine_v10, dry runs, replays: speed with savings, then the exact cases with the layer check
cd /srv/dev/projects/hy41-flash/prefill/work; export LANE=heavy
./build_engine10.sh engine > build10.log 2>&1 || { echo "build failed"; exit 1; }
SIZES="64 128" ./build_engine10.sh dry > dry10.log 2>&1; grep -c PASS dry10.log; grep -E 'FATAL|FAIL|refused' dry10.log | head
REPLAYS=$'32 speed --lean --ahead\n64 code\n64 de\n64 tool' ./build_engine10.sh replay > replay10b.log 2>&1
grep -E '^(HOST|MEASURED|QUEUE|CHECK (kernels|launches|card)|rc|==|FATAL|LOCAL|memguard)' replay10b.log | grep -v 'layer [ 0-9]*[0-9] ok' | cut -c1-330
