#!/bin/bash
# ready.sh   everything on the CPU, one after the other: emulator test program, engine, planted guard, whole lists today against wide, dry runs, replay
W=$(cd "$(dirname "$0")" && pwd); cd $W; export PAUSE=12 EXPECT=replay LANE=heavy; unset VJ_REAL_READS
until grep -q '^built' flow-build.log; do sleep 5; done
./build_engine.sh engine > build2.log 2>&1; tail -1 build2.log; ./plant.sh > plant.log 2>&1; cat plant.log | tail -1
ARMTOK=1920 DRY=$'64 arms --arm-list exact64,wide,fullwide\n64 arms --arm-list whole,exact64,wide\n64 arms --arm-list exact64,fullmath,full64,fullwide\n64 speed\n64 tool --full64' ./build_engine.sh dryarms > dry.log 2>&1; echo "dry PASS $(grep -c 'DRY PASS' dry.log) of $(grep -c '^== dry' dry.log)"
ARMTOK=384 REPLAYS=$'64 arms --arm-list exact64,wide,fullwide --check-ahead\n64 arms --arm-list whole,exact64,wide' ./build_engine.sh replay > replay.log 2>&1; grep -E '^(rc|==|FATAL)' replay.log
./flows.sh
echo READY-DONE
