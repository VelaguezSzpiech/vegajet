#!/bin/bash
# all.sh   build of the test version, dry runs, replays of the card list and of the refusals, plants, lists against engine_v21
cd "$(dirname "$0")"; mkdir -p rp; export ENDFILE=/srv/dev/projects/hy41-flash/plain/work/v21/prompts/p2049.i32
./engine21.sh engine > build.log 2>&1; grep -E " error |^DONE|refused" build.log | head -4; sha256sum < /srv/dev-bulk/builds/hy41/plain/engine_v21t/SHA256SUMS.engine | cut -c1-64 > rp/BUILD
ENDS=$(cat endslist) DRY=$'64 ends\n64 read\n64 read --same8' ./engine21.sh dry > dry.log 2>&1; grep -E "^== |DRY PASS|FATAL|^rc" dry.log | cut -c1-110
one() { DRY= REPLAYS="$2" RS=rs-replay PAUSE=0 ENDTOK=8 ./engine21.sh replay > rp/$1.log 2>&1; echo "$1 $(grep '^rc=' rp/$1.log)"; }
ENDS=$(cat endslist) one short '64 ends'; ENDS=2040,1985,129,=3,=2,=1 one plant '64 ends --plant-ends'; ENDS==1,=2 one nofull '64 ends'
for e in =0 =65 =x 1 = 64; do echo "refuse $e: $(ENDS=$e DRY='64 ends' ./engine21.sh dry 2>&1 | grep -m1 -E 'FATAL|DRY PASS' | cut -c1-120)"; done > refuse.log; cat refuse.log
grep -E "^END.*DIFFER|^ENDS (BEHIND|COVER)|^ROWS128 RAN.*never" rp/plant.log rp/nofull.log | cut -c1-170; python3 -B verdict_test.py > verdict_test.log; grep -v "^ok" verdict_test.log
unset ENDFILE; ./plants21.sh > plants.out 2>&1; grep -E "^BAD|^PLANTS|^LISTS" plants.log | cut -c1-140
