#!/bin/bash
# Build pre34 (clpipe's exchange + joined launches + guard + four tokens ahead) and its CPU checks, at most 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash build37.sh 37 > scr/build37.log 2>&1 </dev/null; echo "build rc=$?"; tail -2 scr/build37.log
$L bash bounds37.sh pre37 > scr/ends-bounds37.log 2>&1 </dev/null; echo "bounds rc=$?"; tail -2 scr/ends-bounds37.log
a=0; d=0; for f in pre36/mod/vj_*.hsaco; do cmp -s $f pre37/mod/$(basename $f) && a=$((a+1)) || { d=$((d+1)); echo differs $(basename $f); }; done; echo "old modules same $a differ $d"

# race check of all packets of a 1,200-token prompt, also with shared unpacking (mine: without, full: with two chains)
mkdir -p order; VJ_ORDER_DUMP=order/p1200 $L ./test_bounds37 > scr/order37-dump.log 2>&1 </dev/null; echo "dump rc=$?"; $L python3 order37.py > scr/order37.log 2>&1; echo "order rc=$?"; tail -8 scr/order37.log | cut -c1-200
