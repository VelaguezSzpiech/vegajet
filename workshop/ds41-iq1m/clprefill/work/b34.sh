#!/bin/bash
# Build pre34 (clpipe's exchange + joined launches + guard + four tokens ahead) and its CPU checks, at most 2.5 GB
cd /srv/dev/projects/ds41-iq1m/clprefill/work; L="systemd-run --user --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19"
$L bash build34.sh 34 > scr/build34.log 2>&1 </dev/null; echo "build rc=$?"; tail -2 scr/build34.log
$L bash bounds34.sh pre34 > scr/ends-bounds34.log 2>&1 </dev/null; echo "bounds rc=$?"; tail -2 scr/ends-bounds34.log
a=0; d=0; for f in pre33/mod/vj_*.hsaco; do cmp -s $f pre34/mod/$(basename $f) && a=$((a+1)) || { d=$((d+1)); echo differs $(basename $f); }; done; echo "old modules same $a differ $d"
for f in 1280 2048 3072 4096; do python3 -c "
import sys;a,b=[open(x,'rb').read() for x in sys.argv[1:]];print('$f',len(a),len(b))" h4/b/vj_ds41_tile_q5k_$f.hsaco pre34/mod/vj_ds41_tile_q5k_${f}_w4.hsaco; done
