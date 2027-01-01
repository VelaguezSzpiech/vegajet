#!/bin/bash
# Build pre47 (clpipe 477c392e + staging c91524bf + encoder-decoder shortcut) and its CPU checks, at most 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=3000M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash build39.sh 47 > scr/build47.log 2>&1 </dev/null; echo "build rc=$?"; tail -2 scr/build47.log; grep -q "^built" scr/build47.log || exit 1
a=0; for f in pre46/mod/vj_*.hsaco; do n=$(basename $f); [ -e pre47/mod/$n ] || { echo "gone $n"; continue; }; cmp -s $f pre47/mod/$n && a=$((a+1)) || echo "differs $n"; done; echo "old modules same $a"
$L bash bounds47.sh pre47 > scr/ends-bounds47.log 2>&1 </dev/null; echo "bounds rc=$?"; tail -2 scr/ends-bounds47.log | cut -c1-420
rm -f order/p1200-*.tsv; VJ_ORDER_DUMP=order/p1200 $L ./test_bounds47 "$PWD/pre47/mod" > scr/order47-dump.log 2>&1 </dev/null; echo "dump rc=$?"; $L python3 order47.py > scr/order47.log 2>&1; echo "order rc=$?"; tail -n 13 scr/order47.log | cut -c1-200
