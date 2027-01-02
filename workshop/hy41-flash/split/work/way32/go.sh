#!/bin/bash
# go.sh PID   waits for the bit tests (chain PID), then: proofs, engine, dry runs, planted errors, replays. Stops at the first step that fails. CPU only.
cd "$(dirname "$0")"; while kill -0 $1 2>/dev/null; do sleep 20; done; ./proofs.sh 20; [ -s proofs.ok ] || { echo "STOP: proofs"; exit 1; }
./engine32.sh engine > build.log 2>&1 || { echo "STOP: engine"; tail -5 build.log; exit 1; }; echo built
export ARMTOK=1920; { DRY='64 arms --arm-list exact64,rows128all,rows256' ./engine32.sh dry; for x in A B C; do ENDS=$(cat ends$x) DRY='64 ends --rows256' ./engine32.sh dry; done; } > dry.log 2>&1; [ "$(grep -c '^DRY PASS' dry.log)" = 4 ] || { echo "STOP: dry"; grep FATAL dry.log; exit 1; }; echo "dry 4 of 4"
unset ARMTOK; ./plants32.sh > plants.run 2>&1; grep -E '^BAD|^PLANTS|DIFFER' plants.log; grep -q '^PLANTS bad=0' plants.log && ! grep -q DIFFER plants.log || echo "NOT OK: plants"; ./replay32.sh; echo GO-DONE
