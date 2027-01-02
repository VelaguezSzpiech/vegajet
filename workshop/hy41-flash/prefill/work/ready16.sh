#!/bin/bash
# ready16.sh SHIM   engine_v16 (decode stamp, times per 128 positions): build, dry runs, replay of the speed load over 1920 tokens, replay over 384 with all arms, state test.
cd /srv/dev/projects/hy41-flash/prefill/work; L=whole,latents,exact64,dense,all64; unset VJ_REAL_READS; export LANE=heavy EXPECT=replay
show() { grep -E '^(rc|==|FATAL|TURNS|PASS SPEED|PASS PART|ARM .*(caches|FAIL|against dense:)|AHEAD|CHECK card|QUEUE card 0|card 0: arena)' $1 | cut -c1-220; }
[ -z "${SKIP_BUILD:-}" ] && { ./build_engine16.sh mod engine > build16.log 2>&1 && grep -q '^DONE mod engine' build16.log || { grep -E ' error: |FAIL|refused' build16.log | head -5; echo "build failed"; exit 1; }; }
ARMTOK=1920 DRY="64 arms --arm-list $L" ./build_engine16.sh dryarms > dry16.log 2>&1; DRY=$'64 code\n64 de --dense\n64 tool --latents\n64 arms --arm-list whole,sites_v1,savings,dense,latents,math64,relay' ./build_engine16.sh dryarms >> dry16.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry16.log) of $(grep -c '^== dry' dry16.log)"
ARMTOK=1920 REPLAYS="64 arms --arm-list $L --check-ahead" ./build_engine16.sh replay > replay16a.log 2>&1; show replay16a.log; ARMTOK=384 REPLAYS=$'64 arms --arm-list whole,all64 --plant-ahead\n64 arms --arm-list whole,exact64,dense,relay,all64,savings --check-ahead' ./build_engine16.sh replay > replay16b.log 2>&1; show replay16b.log; echo "ARMS 1920 DONE"
./state_test16.sh $1 > state_test16.log 2>&1; cut -c1-200 state_test16.log | grep -v '^CHECK'
