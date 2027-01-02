#!/bin/bash
# Build pre40 (clpipe 467c392e + staging c91524bf + encoder-decoder shortcut) and its CPU checks, at most 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=3000M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash build39.sh 40 > scr/build40.log 2>&1 </dev/null; echo "build rc=$?"; tail -2 scr/build40.log
a=0; for f in pre39/mod/vj_*.hsaco; do n=$(basename $f); [ -e pre40/mod/$n ] || { echo "gone $n"; continue; }; cmp -s $f pre40/mod/$n && a=$((a+1)) || echo "differs $n"; done; echo "old modules same $a"
$L bash bounds40.sh pre40 > scr/ends-bounds40.log 2>&1 </dev/null; echo "bounds rc=$?"; tail -2 scr/ends-bounds40.log | cut -c1-400
rm -f order/p1200-*.tsv; VJ_ORDER_DUMP=order/p1200 $L ./test_bounds40 > scr/order40-dump.log 2>&1 </dev/null; echo "dump rc=$?"; $L python3 order40.py > scr/order40.log 2>&1; echo "order rc=$?"; tail -n 9 scr/order40.log | cut -c1-200
