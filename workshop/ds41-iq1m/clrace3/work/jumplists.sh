#!/bin/bash
# jumplists.sh: the 13 steps of prose2's new arm in front of word 46 (place 12,672) in the launch lists, today's and the new switches, build draft2. Order, lost, bounds. Out: jumplists.log
P=/srv/dev/projects/ds41-iq1m; D=/srv/dev-bulk/builds/ds41-iq1m-clprefill/draft2; T=$P/clrace3/work/tmp/jump; cd $P/clprefill/src
export VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_DENSE_P8=3 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 OMP_NUM_THREADS=1
one(){ w=$1; m=$2; v=$3; p=$((12672+w)); n=$T/$w.$m.$v.tsv; f=1; if [ $v = new ]; then x=0xc02028125f5b5ffa; [ $m = 1 ] && x=0x80002000df597ffa; [ $m = 6 ] && x=$((x & ~(1<<53))); else f=0; x=0x20005f5b5ffa; [ $m = 1 ] && x=0x2000df597ffa; fi
 VJ_FLIP_FORM=$f taskset -c 0-8,12-20 nice -n 10 timeout 110 $D/ln/list $D/mod $n $p $m $((x)) >$n.out 2>$n.err; echo "word $w rows $m $v rc=$? $(cat $n.out) | $(python3 -I $P/gate/order_check.py $n | tail -1 | cut -c1-90) | $(python3 -I $P/clctx/src/tests/lost_check.py $n | tail -1 | cut -c1-90) | $(python3 -I $P/clctx/src/tests/bounds_check.py $n.buf | tail -1 | cut -c1-90) | $(grep -hE 'DOWN_TOKS|GU_DEAL|RECORDER' $n.err | tr '\n' ' ')"; }
export -f one; export P D T
for s in 22:3 25:1 26:2 27:4 28:3 30:3 32:2 34:3 37:1 38:1 39:4 40:4 42:4; do for v in today new; do echo ${s%:*} ${s#*:} $v; done; done | xargs -P 6 -L 1 bash -c 'one $0 $1 $2' | sort -k2,2n -k5,5r > $P/clrace3/work/jumplists.log
