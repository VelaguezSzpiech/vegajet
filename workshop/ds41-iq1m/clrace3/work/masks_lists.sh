#!/bin/bash
# masks_lists.sh : launch lists of the draft loop's steps with the switches a pass sets (slots1m's environment), 1 to 6 rows, even and odd: order, lost data, bounds, and which long kernels are in the list
B=/srv/dev-bulk/builds/ds41-iq1m-clrace3; export B O=$B/masks; mkdir -p $O/l
one(){ local k=$1.$2 v=$3 f; f=$O/l/$k.$v.tsv; cd $B/slots
 env VJ_IQ_DENSE_P8=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 VJ_FLOW_OPT=0x20005f5b5ffa VJ_SPEC_OPT_M1=$((0x7022000df597ffa|0x8060000000000000)) VJ_SPEC_OPT_M6=$((0x70220005f5b5ffa|0xc060081200000000)) timeout 300 setarch -R $O/$v $B/s2/mod $f $1 $2 >$f.out 2>&1 || echo "$k $v FAILED $(tail -1 $f.out)"
 echo "$1 rows=$2 $v: $(python3 -I /srv/dev/projects/ds41-iq1m/gate/order_check.py $f 2>&1|tail -1|cut -c1-10) | $(python3 -I tests/lost_check.py $f 2>&1|tail -1|cut -c1-9) | $(python3 -I tests/bounds_check.py $f.buf 2>&1|tail -1|cut -c1-11) | long_sel $(grep -c long_sel $f) idx_scan $(grep -cE 'idx_scan' $f) merge $(grep -c cut_merge $f) old scan $(grep -cE 'wave_score|idx_radix|radix_' $f) csa_rows $(grep -c csa_rows_ $f) gu_deal $(grep -c gu_deal $f)"; }
export -f one; for p in 12672 12673 262336 262337 1047744 1047745; do for m in 1 2 3 4 5 6; do echo $p $m new; [ $m = 6 ] && echo $p $m old; done; done | nice xargs -P8 -L1 bash -c 'one $0 $1 $2' | sort -V
