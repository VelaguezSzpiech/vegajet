#!/bin/bash
# full.sh   build, planted copies, then all.sh and gate.sh
cd /srv/dev/projects/hy41-flash/split/work/ends26; rm -f ready.ok; ./plantbuild.sh > plantbuild.log 2>&1 & cd /srv/dev/projects/hy41-flash/split/work/ends26; ./engine26.sh mod engine > build.log 2>&1; wait; grep -q '^DONE mod engine' build.log && grep -q '^BUILT' plantbuild.log || { echo "BUILD BAD"; exit 1; }
./all.sh > all.log 2>&1; ./gate.sh > gate.log 2>&1; tail -1 gate.log
