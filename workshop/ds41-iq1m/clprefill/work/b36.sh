#!/bin/bash
# Build pre34 (clpipe's exchange + joined launches + guard + four tokens ahead) and its CPU checks, at most 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash build36.sh 36 > scr/build36.log 2>&1 </dev/null; echo "build rc=$?"; tail -2 scr/build36.log
$L bash bounds36.sh pre36 > scr/ends-bounds36.log 2>&1 </dev/null; echo "bounds rc=$?"; tail -2 scr/ends-bounds36.log
a=0; d=0; for f in pre35/mod/vj_*.hsaco; do cmp -s $f pre36/mod/$(basename $f) && a=$((a+1)) || { d=$((d+1)); echo differs $(basename $f); }; done; echo "old modules same $a differ $d"

