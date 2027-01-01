#!/bin/bash
# ready.sh   everything on the CPU, one after the other: modules, engine, planted guards, whole lists today against small, dry runs, replay
W=$(cd "$(dirname "$0")" && pwd); cd $W; export PAUSE=12 EXPECT=replay LANE=heavy; unset VJ_REAL_READS
./build_engine.sh mod engine > build.log 2>&1; tail -1 build.log; ./plant.sh > plant.log 2>&1; tail -1 plant.log
ARMTOK=1920 DRY=$'64 arms --arm-list exact64,same8,same8small\n64 arms --arm-list whole,wide,same8small\n64 arms --arm-list exact64,fullmath,fullwide,fullsmall\n64 speed\n64 tool --full64' ./build_engine.sh dryarms > dry.log 2>&1; echo "dry PASS $(grep -c 'DRY PASS' dry.log) of $(grep -c '^== dry' dry.log)"
ARMTOK=384 REPLAYS=$'64 arms --arm-list exact64,same8,same8small --check-ahead\n64 arms --arm-list exact64,fullmath,fullsmall' ./build_engine.sh replay > replay.log 2>&1; grep -E '^(rc|==|FATAL)' replay.log
./flows.sh > flows.log 2>&1; cat flows.log
echo READY-DONE
