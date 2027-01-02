#!/bin/bash
# Build pre49 (clpipe 497c392e + staging c91524bf + encoder-decoder shortcut) and its CPU checks, at most 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=3000M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash build39.sh 49 > scr/build49.log 2>&1 </dev/null; echo "build rc=$?"; tail -2 scr/build49.log; grep -q "^built" scr/build49.log || exit 1
a=0; for f in pre48/mod/vj_*.hsaco; do n=$(basename $f); [ -e pre49/mod/$n ] || { echo "gone $n"; continue; }; cmp -s $f pre49/mod/$n && a=$((a+1)) || echo "differs $n"; done; echo "old modules same $a"
$L bash bounds49.sh pre49 > scr/ends-bounds49.log 2>&1 </dev/null; echo "bounds rc=$?"; tail -2 scr/ends-bounds49.log | cut -c1-420
rm -f order49/p1200-*.tsv; VJ_ORDER_DUMP=order49/p1200 $L ./test_bounds49 "$PWD/pre49/mod" > scr/order49-dump.log 2>&1 </dev/null; echo "dump rc=$?"; $L python3 order49.py > scr/order49.log 2>&1; echo "order rc=$?"; tail -n 13 scr/order49.log | cut -c1-200
sed 's/48/49/g' taps48.sh > taps49.sh; bash taps49.sh 2>&1 | cut -c1-200
python3 race48.py order49/p1200-cedhand.tsv | grep -E "PASS|FAIL|as built"; $L python3 lost48.py order49/p1200-cedhand.tsv | tail -2
