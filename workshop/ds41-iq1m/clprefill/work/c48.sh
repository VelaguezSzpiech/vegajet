#!/bin/bash
# bounds of build 48 again after a change of the test only, then the handover through lost_check
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=6000M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash bounds48.sh pre48 > scr/ends-bounds48.log 2>&1 </dev/null; echo "bounds rc=$?"; grep -E "PASS|FAIL" scr/ends-bounds48.log | cut -c1-420
$L python3 lost48.py order48/p1200-cedhand.tsv 2>&1 | tail -4; echo "lost rc=${PIPESTATUS[0]}"
