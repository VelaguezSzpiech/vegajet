#!/bin/bash
# ready17.sh SHIM   engine_v17 (decode stamp, times per 128 positions): build, dry runs, replay of the speed load over 1920 tokens, replay over 384 with all arms, state test.
cd /srv/dev/projects/hy41-flash/prefill/work; L=exact64,dense,products,fullmath,full64; unset VJ_REAL_READS; export LANE=heavy EXPECT=replay
show() { grep -E '^(rc|==|FATAL|TURNS|PASS SPEED|PASS PART|ARM .*(caches|FAIL|against (dense|fullmath):)|AHEAD|CHECK card|QUEUE card 0|card 0: arena)' $1 | cut -c1-220; }
[ -z "${SKIP_BUILD:-}" ] && { ./build_engine17.sh mod engine > build17.log 2>&1 && grep -q '^DONE mod engine' build17.log || { grep -E ' error: |FAIL|refused' build17.log | head -5; echo "build failed"; exit 1; }; }
ARMTOK=1920 DRY="64 arms --arm-list $L" ./build_engine17.sh dryarms > dry17.log 2>&1; DRY=$'64 code\n64 de --dense\n64 tool --latents\n64 arms --arm-list whole,sites_v1,savings,dense,latents,math64,relay\n64 speed\n64 speed --whole\n64 de --full64\n64 tool --products' ./build_engine17.sh dryarms >> dry17.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry17.log) of $(grep -c '^== dry' dry17.log)"
ARMTOK=1920 REPLAYS="64 arms --arm-list $L --check-ahead" ./build_engine17.sh replay > replay17a.log 2>&1; show replay17a.log; ARMTOK=384 REPLAYS=$'64 arms --arm-list whole,full64 --plant-ahead\n64 arms --arm-list whole,exact64,dense,relay,all64,savings,fullmath,full64 --check-ahead' ./build_engine17.sh replay > replay17b.log 2>&1; show replay17b.log; echo "ARMS 1920 DONE"
./state_test17.sh $1 > state_test17.log 2>&1; cut -c1-200 state_test17.log | grep -v '^CHECK'
