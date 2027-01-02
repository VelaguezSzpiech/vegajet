#!/bin/bash
# engine, dry, replay, object, emulator test, one after the other
cd /srv/dev/projects/hy41-flash/decode3/work/relay; O=/srv/dev-bulk/builds/hy41/decode3/relay
timeout 5000 ./build.sh engine dry > build3.log 2>&1; echo "engine/dry rc=$? dry PASS $(grep -c '^DRY PASS' build3.log) of $(grep -c '^== dry' build3.log)"
[ -x $O/replay ] || { echo "no engine"; tail -3 build3.log; exit 1; }
timeout 12000 ./build.sh replay > replay3.log 2>&1; echo "replay rc=$? passes $(grep -c '^rc=0' replay3.log) of $(grep -c '^== replay' replay3.log)"
{ echo 'simulator d6476e8ccf61'; for a in "32" "64 0xFFFFFFFF" "128 2"; do timeout 900 ../../../sim.sh python3 -B object.py $a; done; ORDER=1 timeout 900 ../../../sim.sh python3 -B object.py 32; } > object.log 2>&1; grep -E '^(PASS|FAIL)' object.log
(cd $O && timeout 9000 /srv/dev/projects/hy41-flash/sim.sh ./test_relay > test6.log 2>&1); tail -1 $O/test6.log
(cd $O && sha256sum -c --quiet SHA256SUMS.engine && echo sums ok; cat COMMIT)
