#!/bin/bash
# Build pre44 (clpipe 467c392e + staging c91524bf + encoder-decoder shortcut) and its CPU checks, at most 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=3000M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash build39.sh 44 > scr/build44.log 2>&1 </dev/null; echo "build rc=$?"; tail -2 scr/build44.log
a=0; for f in pre43/mod/vj_*.hsaco; do n=$(basename $f); [ -e pre44/mod/$n ] || { echo "gone $n"; continue; }; cmp -s $f pre44/mod/$n && a=$((a+1)) || echo "differs $n"; done; echo "old modules same $a"
$L bash bounds44.sh pre44 > scr/ends-bounds44.log 2>&1 </dev/null; echo "bounds rc=$?"; tail -2 scr/ends-bounds44.log | cut -c1-420
rm -f order/p1200-*.tsv; VJ_ORDER_DUMP=order/p1200 $L ./test_bounds44 "$PWD/pre44/mod" > scr/order44-dump.log 2>&1 </dev/null; echo "dump rc=$?"; $L python3 order44.py > scr/order44.log 2>&1; echo "order rc=$?"; tail -n 9 scr/order44.log | cut -c1-200
