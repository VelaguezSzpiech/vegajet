#!/bin/bash
# Build pre41 (clpipe 467c392e + staging c91524bf + encoder-decoder shortcut) and its CPU checks, at most 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=3000M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash build39.sh 41 > scr/build41.log 2>&1 </dev/null; echo "build rc=$?"; tail -2 scr/build41.log
a=0; for f in pre40/mod/vj_*.hsaco; do n=$(basename $f); [ -e pre41/mod/$n ] || { echo "gone $n"; continue; }; cmp -s $f pre41/mod/$n && a=$((a+1)) || echo "differs $n"; done; echo "old modules same $a"
$L bash bounds41.sh pre41 > scr/ends-bounds41.log 2>&1 </dev/null; echo "bounds rc=$?"; tail -2 scr/ends-bounds41.log | cut -c1-410
rm -f order/p1200-*.tsv; VJ_ORDER_DUMP=order/p1200 $L ./test_bounds41 > scr/order41-dump.log 2>&1 </dev/null; echo "dump rc=$?"; $L python3 order41.py > scr/order41.log 2>&1; echo "order rc=$?"; tail -n 9 scr/order41.log | cut -c1-200
