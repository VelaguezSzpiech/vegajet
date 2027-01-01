#!/bin/bash
# the checks of b49.sh after the dump (that run was stopped from outside)
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=3000M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L python3 order49.py > scr/order49.log 2>&1; echo "order rc=$?"; tail -n 13 scr/order49.log | cut -c1-200
python3 race48.py order49/p1200-cedhand.tsv | grep -E "PASS|FAIL|as built"; $L python3 lost48.py order49/p1200-cedhand.tsv | tail -2
sed 's/48/49/g' taps48.sh > taps49.sh; bash taps49.sh 2>&1 | cut -c1-200
