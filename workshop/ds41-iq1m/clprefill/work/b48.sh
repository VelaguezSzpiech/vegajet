#!/bin/bash
# Build pre48 (clpipe 487c392e + staging c91524bf + encoder-decoder shortcut) and its CPU checks, at most 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=3000M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash build39.sh 48 > scr/build48.log 2>&1 </dev/null; echo "build rc=$?"; tail -2 scr/build48.log; grep -q "^built" scr/build48.log || exit 1
a=0; for f in pre47/mod/vj_*.hsaco; do n=$(basename $f); [ -e pre48/mod/$n ] || { echo "gone $n"; continue; }; cmp -s $f pre48/mod/$n && a=$((a+1)) || echo "differs $n"; done; echo "old modules same $a"
$L bash bounds48.sh pre48 > scr/ends-bounds48.log 2>&1 </dev/null; echo "bounds rc=$?"; tail -2 scr/ends-bounds48.log | cut -c1-420
rm -f order48/p1200-*.tsv; VJ_ORDER_DUMP=order48/p1200 $L ./test_bounds48 "$PWD/pre48/mod" > scr/order48-dump.log 2>&1 </dev/null; echo "dump rc=$?"; $L python3 order48.py > scr/order48.log 2>&1; echo "order rc=$?"; tail -n 13 scr/order48.log | cut -c1-200
