#!/bin/bash
# Build pre45 (clpipe 467c392e + staging c91524bf + encoder-decoder shortcut) and its CPU checks, at most 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=3000M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash build39.sh 45 > scr/build45.log 2>&1 </dev/null; echo "build rc=$?"; tail -2 scr/build45.log; grep -q "^built" scr/build45.log || exit 1
a=0; for f in pre44/mod/vj_*.hsaco; do n=$(basename $f); [ -e pre45/mod/$n ] || { echo "gone $n"; continue; }; cmp -s $f pre45/mod/$n && a=$((a+1)) || echo "differs $n"; done; echo "old modules same $a"
$L bash bounds45.sh pre45 > scr/ends-bounds45.log 2>&1 </dev/null; echo "bounds rc=$?"; tail -2 scr/ends-bounds45.log | cut -c1-420
rm -f order/p1200-*.tsv; VJ_ORDER_DUMP=order/p1200 $L ./test_bounds45 "$PWD/pre45/mod" > scr/order45-dump.log 2>&1 </dev/null; echo "dump rc=$?"; $L python3 order45.py > scr/order45.log 2>&1; echo "order rc=$?"; tail -n 13 scr/order45.log | cut -c1-200
