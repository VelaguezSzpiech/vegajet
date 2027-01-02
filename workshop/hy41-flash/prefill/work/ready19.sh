#!/bin/bash
# ready19.sh SHIM   engine_v19 (decode stamp, times per 128 positions): build, dry runs, replay of the speed load over 1920 tokens, replay over 384 with all arms, state test.
cd /srv/dev/projects/hy41-flash/prefill/work; L=exact64,dense,products,fullmath,full64; unset VJ_REAL_READS; export LANE=heavy EXPECT=replay
show() { grep -E '^(rc|==|FATAL|TURNS|PASS SPEED|PASS PART|ARM .*(caches|FAIL|against (dense|fullmath|full64|fullwide):)|AHEAD|CHECK card|QUEUE card 0|card 0: arena)' $1 | cut -c1-220; }
[ -z "${SKIP_BUILD:-}" ] && { ./build_engine19.sh mod engine > build19.log 2>&1 && grep -q '^DONE mod engine' build19.log || { grep -E ' error: |FAIL|refused' build19.log | head -5; echo "build failed"; exit 1; }; }
ARMTOK=1920 DRY=$'64 arms --arm-list exact64,full64,fullwide\n64 arms --arm-list whole,exact64,wide,full64,fullmath,fullwide\n64 speed\n64 speed --exact64\n64 speed --whole\n64 de --full64' ./build_engine19.sh dryarms > dry19.log 2>&1; echo "dry PASS: $(grep -c 'DRY PASS' dry19.log) of $(grep -c '^== dry' dry19.log)"
for x in "exact64,fullwide" "whole,wide,fullwide"; do ARMTOK=384 DRY="64 arms --arm-list $x" ./build_engine19.sh dryarms 2>&1 | grep -m1 -E 'FATAL|DRY PASS' | sed "s/^/must be refused, $x: /"; done
ARMTOK=1920 REPLAYS=$'64 arms --arm-list exact64,full64,fullwide --check-ahead' ./build_engine19.sh replay > replay19a.log 2>&1; show replay19a.log
ARMTOK=384 REPLAYS=$'64 arms --arm-list whole,exact64,wide,full64,fullmath,fullwide --check-ahead\n64 arms --arm-list exact64,fullwide,full64 --plant-ahead' ./build_engine19.sh replay > replay19b.log 2>&1; show replay19b.log; echo "READY 19 DONE"
