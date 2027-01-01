#!/bin/bash
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=$T/dm1; L=$D/list; A=$((1<<49|1<<45|7<<56)); cd $T
for p in 1200 262128 1047920; do for m in 1 2 3 4 5 6; do x=$([ $m = 1 ] && echo $((0x2000df597ffa|A)) || echo $((0x20005f5b5ffa|A))); k=$p.$m; rm -f $L/$k.staging.tsv*
 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 OMP_NUM_THREADS=1 timeout 300 setarch -R $T/lv/om/order $D/mod $L/$k.staging.tsv $p $m $x > $L/$k.staging.out 2>$L/$k.staging.err || tail -1 $L/$k.staging.err
 echo "$k: switch off = staging $(python3 listcmp.py $L/$k.staging.tsv $L/$k.off.tsv) | arm 0 (copy in memory) = staging $(python3 listcmp.py $L/$k.staging.tsv $L/$k.arm0.tsv)"; done; done; echo DONE
