#!/bin/bash
# same2.sh: engine modules of mod/m14 against the old Down kernels: every IQ1_M and IQ2_XS layer, seven IQ1_S layers; -> same2.log, final2/
cd "$(dirname "$0")"; export BLK=1024 W=2
for x in "29 11 100" "29 13 55" "29 18 200" "29 26 100" "17 10 100" "17 17 55" "17 38 200" "17 39 100" "19 4 100" "19 7 100" "19 12 55" "19 15 55" "19 20 100" "19 25 200" "19 30 100"; do echo "$x"; done | xargs -P2 -L1 bash -c './sim.sh e$0 $1 $2 > final2/L$1-t$2.txt; mv e$0-L$1.json final2/'
for f in final2/L*.txt; do echo "$f"; cat $f; done > same2.log; echo PASS $(grep -c PASS same2.log) FAIL $(grep -c FAIL same2.log)
