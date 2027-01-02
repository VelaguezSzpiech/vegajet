#!/bin/bash
# engine_v14 (v13 plus --second-set): build, dry runs, one normal replay, the second set refused on zeros, the second set run to its end
cd /srv/dev/projects/hy41-flash/prefill/work; export LANE=heavy EXPECT=replay; mkdir -p /srv/dev-bulk/builds/hy41/prefill/engine_v14
./build_engine14.sh mod engine > build14.log 2>&1 || { echo "build failed"; grep error build14.log | cut -c1-300; exit 1; }
SIZES="64 128" ./build_engine14.sh dry > dry14.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry14.log) of $(grep -c '^== dry' dry14.log)"
f='^(rc|==|FATAL|die|SECOND|AGAINST .*passes|JUDGE nudges|JUDGE   nudge 1?[0-9]:.*forced|JUDGE   the last|JUDGE   .*set of|JUDGE [a-z]* (set1 )?way [a-z]* rows [0-9]*: |QUEUE card 0|CHECK (launches|card)|CHECK odd|LOCAL [a-z]* rows|/srv.*Killed)'
REPLAYS=$'64 de\n64 de --second-set\n128 arms --arms' ./build_engine14.sh replay > replay14.log 2>&1; grep -E "$f" replay14.log | cut -c1-190
./build_engine14.sh second > second14.log 2>&1; grep -E "$f" second14.log | cut -c1-190
