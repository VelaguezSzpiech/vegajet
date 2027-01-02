#!/bin/bash
# mchain.sh   after mbuild.sh: lists and waits, then the replay
cd /srv/dev/projects/hy41-flash/split/work/krow
for i in $(seq 120); do grep -qE '^rc' mbuild.log && break; sleep 10; done
grep -q '^rc 0' mbuild.log || { echo "build not clean"; exit 1; }
../../../heavy.sh bash mlists.sh > mlists.log 2>&1; echo "mlists rc $?"
bash replay-m.sh 127 > replay-m.out 2>&1; echo "replay done"
