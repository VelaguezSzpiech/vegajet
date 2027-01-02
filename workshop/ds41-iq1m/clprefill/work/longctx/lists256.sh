#!/bin/bash
# lists256.sh : launch lists of draft256.sh: today's long masks and the new ones, places 12,672 and 262,336 and odd starts, one to six rows, real module files of draft2 (= draft4 = all2)
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=$T/draft2; L=$T/longctx; O=$L/run256; R=/srv/dev/projects/ds41-iq1m; export TMPDIR=$L/tmp VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1; cd $T/pr2
p=$1; m=$2; if [ $m = 1 ]; then o=$((0x7022000df597ffa)); n=$((o|0x8060000000000000)); else o=$((0x70220005f5b5ffa)); n=$((o|0xc060081200000000)); [ $m = 6 ] && [ $p -lt 262000 ] && n=$((n & ~(1<<53))); fi
run(){ f=$O/$p.$m.$1.tsv; rm -f $f $f.buf; VJ_IQ_DENSE_P8=$3 timeout 280 setarch -R $L/order $D/mod $f $p $m $2 > $f.out 2>$f.err; rc=$?
 echo "$p $m $1 rc=$rc order $(python3 -I $R/gate/order_check.py $f 2>&1 | tail -1 | cut -c1-5) lost $(python3 -I tests/lost_check.py $f 2>&1 | tail -1 | cut -c1-10) bounds $(python3 -I tests/bounds_check.py $f.buf 2>&1 | tail -1 | cut -c1-12) | csa_rows $(grep -c csa_rows $f) p8 $(grep -c q5k_p8 $f) scan $(grep -c idx_scan $f) cut $(grep -c idx_cut $f) long_sel $(grep -c long_sel $f) gu_deal $(grep -c gu_deal $f) toks $(grep -c down_toks $f)"; }
run today $o 0; run new $n 3
