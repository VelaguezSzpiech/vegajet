#!/bin/bash
# engine, dry, replay, object, emulator test, one after the other
cd /srv/dev/projects/hy41-flash/decode3/work/relay; O=/srv/dev-bulk/builds/hy41/decode3/relay
timeout 5000 ./build.sh mod engine dry > build4.log 2>&1; echo "engine/dry rc=$? dry PASS $(grep -c '^DRY PASS' build4.log) of $(grep -c '^== dry' build4.log)"
[ -x $O/replay ] || { echo "no engine"; tail -3 build4.log; exit 1; }
timeout 12000 ./build.sh replay > replay4.log 2>&1; echo "replay rc=$? passes $(grep -c '^rc=0' replay4.log) of $(grep -c '^== replay' replay4.log)"
(cd $O && sha256sum -c --quiet SHA256SUMS.engine && echo sums ok; cat COMMIT)
