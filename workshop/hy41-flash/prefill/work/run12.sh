#!/bin/bash
# engine_v12: build, dry runs, replays of the two short jobs (split with tool, arms with and without split)
cd /srv/dev/projects/hy41-flash/prefill/work; export LANE=heavy; mkdir -p /srv/dev-bulk/builds/hy41/prefill/engine_v12
./build_engine12.sh mod engine > build12.log 2>&1 || { echo "build failed"; grep error build12.log | cut -c1-300; exit 1; }
SIZES="64 128" ./build_engine12.sh dry > dry12.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry12.log) of $(grep -c '^== dry' dry12.log)"; grep -E 'FATAL|FAIL|refused' dry12.log | head
REPLAYS=$'128 arms --arms\n128 arms --arms-without-split\n128 tool --split' EXPECT="replay" ./build_engine12.sh replay > replay12.log 2>&1
grep -E '^(EXPECTED|HOST|QUEUE|CHECK (launches|card)|rc|==|FATAL|ARM|JUDGE tool.*(PASS|FAIL)$|/srv.*Killed|MEASURED)' replay12.log | grep -v 'all logits' | cut -c1-170
