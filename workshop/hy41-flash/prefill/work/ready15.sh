#!/bin/bash
# ready15.sh SHIM   everything engine_v15 needs before the cards. First what the speed load with 64 rows needs, then the state test and the replays of verdicts.
cd /srv/dev/projects/hy41-flash/prefill/work; L=whole,sites_v1,savings,dense,latents,math64,all64; unset VJ_REAL_READS; export LANE=heavy EXPECT=replay
show() { grep -E '^(rc|==|FATAL|TURNS|PASS SPEED|ARM .*(caches|FAIL|math64:)|JUDGE [a-z]* way [a-z]* rows [0-9]*: |LOCAL [a-z]* rows|CHECK card|QUEUE card 0|FAIL SO FAR|STATE|card 0: arena)' $1 | cut -c1-190; }
./build_engine15.sh mod engine > build15.log 2>&1 && grep -q '^DONE mod engine' build15.log || { grep -E ' error: |FAIL|refused' build15.log | head -5; echo "build failed"; exit 1; }
SIZES="64 128" ./build_engine15.sh dryarms > dry15.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry15.log) of $(grep -c '^== dry' dry15.log)"
REPLAYS="64 arms --arm-list $L" ./build_engine15.sh replay > replay15a.log 2>&1; show replay15a.log; echo "ARMS 64 DONE"
./state_test.sh $1 > state_test.log 2>&1; cut -c1-200 state_test.log | grep -v '^CHECK'
REPLAYS=$'64 de --all64\n64 tool --all64\n64 code --all64\n128 tool --dense' ./build_engine15.sh replay > replay15.log 2>&1; show replay15.log
