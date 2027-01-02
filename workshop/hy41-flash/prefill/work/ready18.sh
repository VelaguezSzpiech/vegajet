#!/bin/bash
# ready18.sh SHIM   engine_v18 (decode stamp, times per 128 positions): build, dry runs, replay of the speed load over 1920 tokens, replay over 384 with all arms, state test.
cd /srv/dev/projects/hy41-flash/prefill/work; L=exact64,dense,products,fullmath,full64; unset VJ_REAL_READS; export LANE=heavy EXPECT=replay
show() { grep -E '^(rc|==|FATAL|TURNS|PASS SPEED|PASS PART|ARM .*(caches|FAIL|against (dense|fullmath):)|AHEAD|CHECK card|QUEUE card 0|card 0: arena)' $1 | cut -c1-220; }
[ -z "${SKIP_BUILD:-}" ] && { ./build_engine18.sh mod engine > build18.log 2>&1 && grep -q '^DONE mod engine' build18.log || { grep -E ' error: |FAIL|refused' build18.log | head -5; echo "build failed"; exit 1; }; }
ARMTOK=1920 DRY="64 arms --arm-list $L" ./build_engine18.sh dryarms > dry18.log 2>&1; DRY=$'64 code\n64 de --dense\n64 tool --latents\n64 arms --arm-list whole,sites_v1,savings,dense,latents,math64,relay\n64 speed\n64 speed --whole\n64 de --full64\n64 yard4 --full64\n64 tool --products' ./build_engine18.sh dryarms >> dry18.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry18.log) of $(grep -c '^== dry' dry18.log)"
ARMTOK=384 REPLAYS=$'64 arms --arm-list whole,full64 --plant-ahead\n64 arms --arm-list whole,exact64,dense,relay,all64,savings,fullmath,full64 --check-ahead' ./build_engine18.sh replay > replay18b.log 2>&1; show replay18b.log
REPLAYS=$'64 de --full64\n64 yard1 --full64\n64 code --full64\n64 tool' ./build_engine18.sh replay > replay18.log 2>&1; grep -E '^(rc|==|FATAL|WAY|JUDGED|YARD|JUDGE [a-z0-9]* way [a-z0-9]* rows [0-9]*:|JUDGE .*(A1|A2|A3|A4|remark)|LOCAL [a-z0-9]* rows|CHECK card 0|FAIL SO FAR)' replay18.log | cut -c1-190; echo "REPLAYS DONE"
./state_test18.sh $1 > state_test18.log 2>&1; cut -c1-200 state_test18.log | grep -v '^CHECK'
