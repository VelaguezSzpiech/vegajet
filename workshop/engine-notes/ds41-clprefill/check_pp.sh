#!/bin/bash
# check_pp.sh: tile bounds of p2/ in the three storage forms and with one wrong entry, then the decode launch lists against dm1
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=$T/p2; cd $T/pp; export TMPDIR=$T/tmp
g++ -std=c++17 -O2 -fopenmp -I$T/gbuild-pp/generated -I. -Iinclude -Itools -I/usr/include/libdrm -o $D/t/bounds tests/test_iq_tile_bounds.cpp $(ls $D/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill') -lpthread -ldl 2>&1 | grep error
x(){ local n=$1; shift; env "$@" $D/t/bounds $D/mod > $D/b.$n.log 2>&1; echo "bounds $n rc=$? | $(grep -E 'PASS|FAIL|FORM' $D/b.$n.log | tail -3 | cut -c1-260 | tr '\n' '|')"; }
x wrong VJ_IQ_DENSE_P8=1 VJ_P8_WRONG=1 VJ_DEFAULT_ONLY=1; x def1 VJ_IQ_DENSE_P8=1 VJ_DEFAULT_ONLY=1; x def0 VJ_DEFAULT_ONLY=1; x tight1 VJ_IQ_DENSE_P8=1 VJ_TIGHT=1
x all1 VJ_IQ_DENSE_P8=1; x all0 VJ_X=0
L=$D/list; A=$((1<<49|1<<45|7<<56)); cd $T; for p in 1200 262128 1047920; do for m in 1 2 3 4 5 6; do o=$([ $m = 1 ] && echo $((0x2000df597ffa|A)) || echo $((0x20005f5b5ffa|A))); k=$p.$m
 for f in off stored; do e=VJ_X=0; [ $f = stored ] && e=VJ_IQ_DENSE_P8=1; rm -f $L/$k.$f.tsv*; env $e VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 OMP_NUM_THREADS=1 timeout 300 setarch -R $L/order $D/mod $L/$k.$f.tsv $p $m $o > $L/$k.$f.out 2>$L/$k.$f.err || tail -1 $L/$k.$f.err; done
 echo "$k: p8 off = dm1 $(python3 listcmp.py $T/dm1/list/$k.off.tsv $L/$k.off.tsv) | stored as p8 = dm1 $(python3 listcmp.py $T/dm1/list/$k.stored.tsv $L/$k.stored.tsv)"; done; done; echo DONE
